from itertools import islice
import pytorch_lightning as pl
import torch
from torch.optim import lr_scheduler, optimizer
import torch.nn.functional as F

import utils
from models import helper
from failure import dump_failure_cases


class VPRModel(pl.LightningModule):
    """This is the main model for Visual Place Recognition
    we use Pytorch Lightning for modularity purposes.

    Args:
        pl (_type_): _description_
    """

    def __init__(self,
        #---- Backbone
        backbone_arch='resnet50',
        backbone_config={},
        
        #---- Aggregator
        agg_arch='ConvAP',
        agg_config={},

        #---- MemVPR
        mem_config={},
        memformer_config={},
        
        #---- Train hyperparameters
        lr=0.03, 
        optimizer='sgd',
        weight_decay=1e-1,
        momentum=0.9,
        lr_sched='linear',
        lr_sched_args = {
            'start_factor': 1,
            'end_factor': 0.2,
            'total_iters': 4000,
        },
        
        #----- Loss
        loss_name='MultiSimilarityLoss', 
        miner_name='MultiSimilarityMiner', 
        miner_margin=0.1,
        faiss_gpu=False
    ):
        super().__init__()

        # Backbone
        self.encoder_arch = backbone_arch
        self.backbone_config = backbone_config
        
        # Aggregator
        self.agg_arch = agg_arch
        self.agg_config = agg_config

        # MemVPR
        self.mem_config = mem_config
        self.memformer_config = memformer_config

        # Train hyperparameters
        self.lr = lr
        self.optimizer = optimizer
        self.weight_decay = weight_decay
        self.momentum = momentum
        self.lr_sched = lr_sched
        self.lr_sched_args = lr_sched_args

        # Loss
        self.loss_name = loss_name
        self.miner_name = miner_name
        self.miner_margin = miner_margin
        
        self.save_hyperparameters() # write hyperparams into a file
        
        self.loss_fn = utils.get_loss(loss_name)
        self.miner = utils.get_miner(miner_name, miner_margin)
        self.batch_acc = [] # we will keep track of the % of trivial pairs/triplets at the loss level 

        self.logit_lamb = torch.nn.Parameter(torch.tensor(-3.0))  # sigmoid(-3)≈0.047

        self.cls_proj = None

        self.faiss_gpu = faiss_gpu
        
        # ----------------------------------
        # get the backbone and the aggregator
        self.backbone = helper.get_backbone(backbone_arch, backbone_config)
        self.aggregator = helper.get_aggregator(agg_arch, agg_config)
        self.token_memory = helper.get_token_memory(mem_config)
        self.memformer = helper.get_memformer(memformer_config)

        # For validation in Lightning v2.0.0
        self.val_outputs = []
        self.freeze_backbone_and_salad()
        
    def forward(self, x):
        # x: [T,3,H,W] or [B,T,3,H,W]
        if x.ndim == 5:
            return self._forward_batch_seq(x)   # [B, D]
        else:
            raise ValueError(f"Unsupported input shape {x.shape}")

    def _forward_batch_seq(self, x_bt):
        is_baseline = False

        B, T, C, H, W = x_bt.shape
        device = x_bt.device

        # batched reset
        self.token_memory.reset(B=B, device=device)

        # prev enhanced tokens to be used as candidates at time t (i.e., \tilde{Y}_{t-1})
        prev_enh_for_mem = None

        Hf = Wf = Ctok = None

        # keep last raw_feat (for baseline d0), and last enhanced outputs (for d1)
        raw_feat_last = None
        enh_cls_last = None
        enh_tokens_last = None

        for t in range(T):
            if is_baseline and t != T - 1:
                continue

            raw_feat = self.backbone(x_bt[:, t])  # backbone is frozen
            raw_feat_last = raw_feat

            tokens, cls_tok, Hf, Wf, Ctok = self._parse_backbone_features(raw_feat, B, device, Hf, Wf)

            # ------------------------------------------------------------
            # (1) PRE-UPDATE: build M_t using current-frame CLS and Y_t,
            #     scoring candidates from (M_{t-1} ∪ \tilde{Y}_{t-1})
            # ------------------------------------------------------------
            if prev_enh_for_mem is None:
                # at t=1, we don't have \tilde{Y}_{t-1}; use current tokens as a safe bootstrap candidate
                prev_val = tokens
            else:
                prev_val = prev_enh_for_mem  # \tilde{Y}_{t-1}

            self.token_memory.update_mem(
                prev_val=prev_val,              # candidates include prev tokens
                cur_val=tokens,                 # novelty is computed w.r.t. current tokens
                cur_feat=cls_tok.squeeze(1),    # IMPORTANT: use current-frame (raw) CLS for relevance
                H=Hf if Hf is not None else 16
            )

            # ------------------------------------------------------------
            # (2) FUSION: MemFormer attends over UPDATED memory M_t
            # ------------------------------------------------------------
            cur_tokens = torch.cat([cls_tok, tokens], dim=1)  # [B,1+N,D]
            enh_cls, enh_tokens = self.memformer(
                cur_tokens, self.token_memory, H=Hf if Hf is not None else 16
            )

            # store for next step candidates: \tilde{Y}_t
            prev_enh_for_mem = enh_tokens.detach()

            # keep last outputs for descriptor computation
            enh_cls_last = enh_cls
            enh_tokens_last = enh_tokens

        # -------------------------
        # Descriptor head + lambda mixing
        # -------------------------
        if raw_feat_last is None or enh_tokens_last is None or enh_cls_last is None:
            raise RuntimeError("Sequence forward produced empty outputs.")

        # sequence-enhanced descriptor d1
        if getattr(self.aggregator, "expects_tokens", False):
            d1 = self.aggregator((enh_cls_last, enh_tokens_last))
        else:
            if (Hf is None) or (Wf is None):
                Hf = int((enh_tokens_last.size(1)) ** 0.5)
                Wf = enh_tokens_last.size(1) // Hf
            feat_last = enh_tokens_last.transpose(1, 2).reshape(B, Ctok, Hf, Wf)
            d1 = self.aggregator((feat_last, enh_cls_last))

        # baseline descriptor d0 (frozen pipeline output on last frame)
        d0 = self.aggregator(raw_feat_last)

        lamb = torch.sigmoid(self.logit_lamb)
        desc = torch.nn.functional.normalize(d0 + lamb * (d1 - d0), p=2, dim=-1)

        if is_baseline:
            desc = self.aggregator(raw_feat_last)

        return desc

    def _parse_backbone_features(self, raw_feat, B, device, Hf=None, Wf=None):
        feat, cls = None, None
        if isinstance(raw_feat, (list, tuple)) and len(raw_feat) >= 1:
            feat = self._select_tensor(raw_feat[0])
            if len(raw_feat) >= 2:
                cls = self._select_tensor(raw_feat[1])
        else:
            feat = self._select_tensor(raw_feat)

        if feat is None:
            raise ValueError("Backbone returned no tensor output")

        # tokens: [B,N,D]
        if feat.ndim == 4:
            # [B,C,Hf,Wf] -> [B,N,C]
            _, Ctok, Hf_out, Wf_out = feat.shape
            Hf = Hf_out if Hf is None else Hf
            Wf = Wf_out if Wf is None else Wf
            tokens = feat.flatten(2).transpose(1, 2)  # [B,N,D]
        elif feat.ndim == 3:
            # [B,N,D]
            _, Ntok, Ctok = feat.shape
            tokens = feat
            if Hf is None or Wf is None:
                Hf = int((Ntok) ** 0.5)
                Wf = Ntok // Hf
        else:
            raise ValueError(f"Unsupported backbone output shape: {feat.shape}")

        # cls_tok: [B,1,D]
        if cls is not None:
            if cls.ndim == 3:
                cls = cls.squeeze(1)  # [B,Dc]
            cls = cls.view(B, -1)
            Dc = cls.size(-1)
            if Dc != Ctok:
                if self.cls_proj is None:
                    self.cls_proj = torch.nn.Linear(Dc, Ctok).to(device)
                cls_tok = self.cls_proj(cls).unsqueeze(1)  # [B,1,D]
            else:
                cls_tok = cls.unsqueeze(1)  # [B,1,D]
        else:
            cls_tok = torch.zeros(B, 1, Ctok, device=device)

        return tokens, cls_tok, Hf, Wf, Ctok
    
    def _select_tensor(self, x):
        if torch.is_tensor(x): return x
        if isinstance(x, (list, tuple)):
            for t in x:
                if torch.is_tensor(t): return t
        return None
    
    def configure_optimizers(self):
        gate_params  = []
        lamb_params  = []
        agg_params   = []
        rest_params  = []

        agg_param_ids = {id(p) for p in self.aggregator.parameters()}

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue

            # 1) aggregator (if frozen, it won't enter here)
            if id(param) in agg_param_ids:
                agg_params.append(param)

            # 2) separate lambda (logit_lamb)
            elif name == "logit_lamb":
                lamb_params.append(param)

            # 3) gate
            elif "gate" in name:
                gate_params.append(param)

            # 4) rest
            else:
                rest_params.append(param)

        # --- LR Setup ---
        base_lr = self.lr
        lamb_lr = self.lr * 5.0   # <- adjust multiplier here (usually starts between 10~100)
        gate_lr = self.lr   # you can also increase gate lr separately if needed

        optimizer_grouped_parameters = [
            {"params": rest_params, "lr": base_lr, "weight_decay": self.weight_decay},
            {"params": gate_params, "lr": gate_lr, "weight_decay": 0.0},
            {"params": lamb_params, "lr": lamb_lr, "weight_decay": 0.0},  # <-- core
            {"params": agg_params,  "lr": base_lr, "weight_decay": self.weight_decay},
        ]

        if self.optimizer.lower() == "sgd":
            optimizer = torch.optim.SGD(optimizer_grouped_parameters, momentum=self.momentum)
        elif self.optimizer.lower() == "adamw":
            optimizer = torch.optim.AdamW(optimizer_grouped_parameters)
        elif self.optimizer.lower() == "adam":
            optimizer = torch.optim.Adam(optimizer_grouped_parameters)
        else:
            raise ValueError(f"Optimizer {self.optimizer} has not been added")

        # scheduler (using original logic)
        if self.lr_sched.lower() == "multistep":
            scheduler = lr_scheduler.MultiStepLR(
                optimizer, milestones=self.lr_sched_args["milestones"], gamma=self.lr_sched_args["gamma"]
            )
        elif self.lr_sched.lower() == "cosine":
            scheduler = lr_scheduler.CosineAnnealingLR(optimizer, self.lr_sched_args["T_max"])
        elif self.lr_sched.lower() == "linear":
            scheduler = lr_scheduler.LinearLR(
                optimizer,
                start_factor=self.lr_sched_args["start_factor"],
                end_factor=self.lr_sched_args["end_factor"],
                total_iters=self.lr_sched_args["total_iters"],
            )

        return [optimizer], [scheduler]

        
    #  The loss function call (this method will be called at each training iteration)
    def loss_function(self, descriptors, labels):
        # we mine the pairs/triplets if there is an online mining strategy
        if self.miner is not None:
            miner_outputs = self.miner(descriptors, labels)
            loss = self.loss_fn(descriptors, labels, miner_outputs)
            
            # calculate the % of trivial pairs/triplets 
            # which do not contribute in the loss value
            nb_samples = descriptors.shape[0]
            nb_mined = len(set(miner_outputs[0].detach().cpu().numpy()))
            batch_acc = 1.0 - (nb_mined/nb_samples)

        else: # no online mining
            loss = self.loss_fn(descriptors, labels)
            batch_acc = 0.0
            if type(loss) == tuple: 
                # somes losses do the online mining inside (they don't need a miner objet), 
                # so they return the loss and the batch accuracy
                # for example, if you are developping a new loss function, you might be better
                # doing the online mining strategy inside the forward function of the loss class, 
                # and return a tuple containing the loss value and the batch_accuracy (the % of valid pairs or triplets)
                loss, batch_acc = loss

        # keep accuracy of every batch and later reset it at epoch start
        self.batch_acc.append(batch_acc)
        # log it
        self.log('b_acc', sum(self.batch_acc) /
                len(self.batch_acc), prog_bar=True, logger=True)
        return loss
    
    def train(self, mode=True):
        """
        Called when PyTorch Lightning switches to train mode.
        Forces Backbone and Aggregator to remain in eval mode at all times.
        """
        super().train(mode)
        
        # Keep Backbone and Aggregator in eval mode (Dropout off, BN running stats off)
        self.backbone.eval()
        self.aggregator.eval()
    
        return self
    
    # This is the training step that's executed at each iteration
    def training_step(self, batch, batch_idx):
        lr = self.optimizers().param_groups[0]["lr"]
        self.log("lr", lr, prog_bar=True, on_step=True, logger=True)

        if len(batch) == 3:
            images, triplets_local, triplets_global = batch  # triplets_local: [B*nNeg, 3]
            if batch_idx == 0 and self.global_step == 0:
                self.print("[CHECK] triplets_global[0] =", triplets_global[0].tolist())
            descriptors = self(images)  # [B*(2+nNeg), D]

            # --- Label Generation ---
            labels = self._generate_triplet_labels(descriptors, triplets_local)

            # --- Monitoring: Once per epoch ---
            if hasattr(self, "memformer") and hasattr(self.memformer, "gate_raw"):
                alpha = torch.sigmoid(self.memformer.gate_raw).mean()
                self.log("alpha_mean", alpha, prog_bar=True, on_step=False, on_epoch=True, logger=True)

            desc_norm = F.normalize(descriptors.detach(), dim=-1)
            emb_var = desc_norm.var(dim=0).mean()
            self.log("emb_var", emb_var, prog_bar=False, on_step=False, on_epoch=True, logger=True)

            # --- Loss ---
            loss = self.loss_function(descriptors, labels)
            self.log('loss', float(loss.detach().cpu()), prog_bar=True, logger=True)

            self.log("dbg_gate_attn_mean", self.memformer.dbg_gate_attn_mean, on_epoch=True, prog_bar=True)
            self.log("dbg_gate_attn_std",  self.memformer.dbg_gate_attn_std,  on_epoch=True)
            self.log("dbg_gate_attn_sat0", self.memformer.dbg_gate_attn_sat0, on_epoch=True)
            self.log("dbg_gate_attn_sat1", self.memformer.dbg_gate_attn_sat1, on_epoch=True)

            self.log("dbg_gate_ffn_mean", self.memformer.dbg_gate_ffn_mean, on_epoch=True, prog_bar=True)

            self.log("lambda", torch.sigmoid(self.logit_lamb).detach(), on_step=False, on_epoch=True, prog_bar=True)
            self.log("logit_lamb", self.logit_lamb.detach(), on_step=False, on_epoch=True)

            return {'loss': loss}

        else:
            raise NotImplementedError("Triplet-based training only supported.")
            
    def _generate_triplet_labels(self, descriptors, triplets_local):
        N_all = descriptors.size(0)
        labels = torch.full((N_all,), -1, dtype=torch.long, device=descriptors.device)

        # Fix (q,p) pairs to a single gid
        qp2gid = {}
        next_gid = 0
        neg_gid_base = N_all  # Assign unique IDs from here to avoid collision
        next_neg_gid = neg_gid_base

        # Each row: [q_idx, p_idx, n_idx]
        for row in triplets_local.tolist():
            q_idx, p_idx, n_idx = row

            key = (q_idx, p_idx) if q_idx <= p_idx else (p_idx, q_idx)  # Order-independent mapping
            if key not in qp2gid:
                qp2gid[key] = next_gid
                next_gid += 1
            gid = qp2gid[key]

            # Same gid for q, p
            labels[q_idx] = gid
            labels[p_idx] = gid

            # Each negative always gets a unique label
            if labels[n_idx].item() == -1:
                labels[n_idx] = next_neg_gid
                next_neg_gid += 1

        # Safely fill unique labels for any remaining -1
        if (labels == -1).any():
            missing = torch.nonzero(labels == -1, as_tuple=False).flatten()
            base = next_neg_gid
            labels[missing] = torch.arange(base, base + missing.numel(), device=labels.device)

        seen = {}
        for row in triplets_local.tolist():
            q_idx, p_idx, n_idx = row
            key = (q_idx, p_idx)
            gid = qp2gid[(min(q_idx,p_idx), max(q_idx,p_idx))]

            for idx in [q_idx, p_idx]:
                if idx in seen and seen[idx] != gid:
                    print("[OVERWRITE]", idx, "was", seen[idx], "now", gid, "due to pair", key)
                seen[idx] = gid
                
        return labels

    def on_after_backward(self):
        # Check if grad exists after backward
        memformer_grad_norm = 0.0
        for p in self.memformer.parameters():
            if p.grad is not None:
                memformer_grad_norm += p.grad.norm().item() ** 2
        memformer_grad_norm = memformer_grad_norm ** 0.5
        self.log("dbg_mem_grad_norm", float(memformer_grad_norm), prog_bar=True, on_step=True, logger=True)
    
    def on_train_epoch_end(self):
        # we empty the batch_acc list for next epoch
        self.batch_acc = []

    # For validation, we will also iterate step by step over the validation set
    # this is the way Pytorch Lghtning is made. All about modularity, folks.
    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        # Batch structure could be (images, idx[, old_idx]) or (places, labels) or just images
        if isinstance(batch, (list, tuple)):
            places = batch[0]
        else:
            places = batch

        descriptors = self(places)

        # Allocate bucket
        if dataloader_idx >= len(self.val_outputs):
            self.val_outputs.extend([[] for _ in range(dataloader_idx + 1 - len(self.val_outputs))])

        self.val_outputs[dataloader_idx].append(descriptors.detach().cpu())
        return descriptors.detach().cpu()
    
    def on_validation_epoch_start(self):
        # reset the outputs list
        vloaders = self.trainer.datamodule.val_dataloader()
        if isinstance(vloaders, (list, tuple)):
            n = len(vloaders)
        else:
            n = 1
        self.val_outputs = [[] for _ in range(n)]
    
    def on_validation_epoch_end(self):
        # Outputs accumulated during the current epoch
        val_step_outputs = self.val_outputs

        # Obtain validation loaders list
        vloaders = self.trainer.datamodule.val_dataloader()
        if not isinstance(vloaders, (list, tuple)):
            vloaders = [vloaders]

        for i, vloader in enumerate(vloaders):
            val_dataset = getattr(vloader, 'dataset', None)
            feats = torch.concat(val_step_outputs[i], dim=0)  # [R+Q, D]

            # Reference/Query split criteria
            if hasattr(val_dataset, 'num_references'):
                num_references = val_dataset.num_references
            elif hasattr(val_dataset, 'database_num'):
                num_references = val_dataset.database_num
            else:
                raise RuntimeError("Validation dataset must expose 'num_references' or 'database_num'.")

            # GT positives
            if hasattr(val_dataset, 'get_positives'):
                positives = val_dataset.get_positives()
            elif hasattr(val_dataset, 'pIdx'):
                positives = val_dataset.pIdx
            else:
                raise RuntimeError("Validation dataset must expose 'get_positives()' or 'pIdx'.")

            r_list = feats[:num_references]
            q_list = feats[num_references:]
            pitts_dict = utils.get_validation_recalls(
                r_list=r_list,
                q_list=q_list,
                k_values=[1, 5, 10, 15, 20, 50, 100],
                gt=positives,
                print_results=True,
                dataset_name=getattr(val_dataset, 'name', f'val_{i}'),
                faiss_gpu=self.faiss_gpu
            )

            # Use dataset.name for logs if available, otherwise substitute with the index
            val_set_name = getattr(val_dataset, 'name', f'val_{i}')
            self.log(f'{val_set_name}/R1',  pitts_dict[1],  on_step=False, prog_bar=False, logger=True, on_epoch=True)
            self.log(f'{val_set_name}/R5',  pitts_dict[5],  on_step=False, prog_bar=False, logger=True, on_epoch=True)
            self.log(f'{val_set_name}/R10', pitts_dict[10], on_step=False, prog_bar=False, logger=True, on_epoch=True)
            self.log(f'{val_set_name}/R20', pitts_dict[20], on_step=False, prog_bar=False, logger=True, on_epoch=True)

        # Initialize for the next epoch
        self.val_outputs = []

    def freeze_backbone_and_salad(self):
        # Backbone freeze
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()

        # SALAD Aggregator freeze
        for p in self.aggregator.parameters():
            p.requires_grad = False
        self.aggregator.eval()

        print(">>> Backbone + aggregator frozen. Only MemFormer and Memory modules will be trained.")

    @torch.no_grad()
    def debug_print_triplet_filenames(
        self,
        trainer,
        batch,
        max_triplets=1,
        max_negs=3,
    ):
        """
        Output query / positive / negative sequence filenames for a batch
        """
        if not (isinstance(batch, (list, tuple)) and len(batch) == 3):
            print("[DEBUG] Batch format unexpected")
            return

        _, _, triplets_global = batch
        ds = trainer.datamodule.train_set

        tg = triplets_global.detach().cpu()
        B = tg.shape[0]
        nNeg = tg.shape[1] - 2

        print("\n================ DEBUG TRIPLET FILENAMES ================")

        for b in range(min(B, max_triplets)):
            q = int(tg[b, 0])
            p = int(tg[b, 1])
            negs = [int(x) for x in tg[b, 2:2 + min(nNeg, max_negs)]]

            print(f"\n[Triplet {b}]")
            print(f"  query idx = {q}")
            print(f"  pos   idx = {p}")
            print(f"  neg   idx = {negs}")

            # -------- QUERY --------
            print("  QUERY sequence:")
            for f in ds.q_paths[q].split(','):
                print("    ", f)

            # -------- POSITIVE --------
            print("  POSITIVE sequence:")
            for f in ds.db_paths[p].split(','):
                print("    ", f)

            # -------- NEGATIVES --------
            for i, ni in enumerate(negs):
                print(f"  NEGATIVE[{i}] sequence:")
                for f in ds.db_paths[ni].split(','):
                    print("    ", f)

        print("\n=========================================================\n")

        soft = set(ds.nonNegIdx[q]) if hasattr(ds, "nonNegIdx") else set()
        for ni in negs:
            if ni in soft:
                print(f"[WARN] NEG {ni} is in nonNegIdx (soft positive set) for query {q}")



    def on_fit_start(self):
        opt = self.optimizers()
        opt_params = {id(p) for g in opt.param_groups for p in g["params"]}

        total = 0
        req = 0
        in_opt = 0

        for p in self.memformer.parameters():
            total += p.numel()
            if p.requires_grad:
                req += p.numel()
            if id(p) in opt_params:
                in_opt += p.numel()

        self.print(
            f"[CHECK][memformer] total={total:,} "
            f"requires_grad={req:,} in_optimizer={in_opt:,}"
        )
    
    def on_train_batch_start(self, batch, batch_idx):
        if batch_idx == 0 and self.global_step == 0:
            self._w0 = {n: p.detach().clone() for n,p in self.memformer.named_parameters() if p.requires_grad}


    @torch.no_grad()
    def online_desc_memvpr(self, x_bt):
        B,T,C,H,W = x_bt.shape
        device = x_bt.device

        self.token_memory.reset(B=B, device=device)
        last_enh = None
        Hf=Wf=Ctok=None
        descs = []

        for t in range(T):
            raw_feat = self.backbone(x_bt[:, t])

            tokens, cls_tok, Hf, Wf, Ctok = self._parse_backbone_features(raw_feat, B, device, Hf, Wf)

            cur_tokens = torch.cat([cls_tok, tokens], dim=1)  # [B,1+N,D]

            enh_cls, enh_tokens = self.memformer(cur_tokens, self.token_memory, H=Hf if Hf else 16)
            if enh_cls.ndim == 3: enh_cls = enh_cls.squeeze(1)

            prev_val = tokens if last_enh is None else last_enh
            self.token_memory.update_mem(prev_val=prev_val, cur_val=tokens, cur_feat=enh_cls, H=Hf if Hf else 16)
            last_enh = enh_tokens

            if getattr(self.aggregator, "expects_tokens", False):
                d_t = self.aggregator((enh_cls, enh_tokens))
            else:
                feat_t = enh_tokens.transpose(1,2).reshape(B, Ctok, Hf, Wf)
                d_t = self.aggregator((feat_t, enh_cls))

            descs.append(d_t)

        return torch.stack(descs, dim=1)  # [B,T,D]
    
    @torch.no_grad()
    def online_desc_baseline(self, x_bt):
        """
        Independent baseline per frame: feature descriptors using backbone+aggregator
        return: [B,T,D]
        """
        B, T, C, H, W = x_bt.shape
        descs = []
        for t in range(T):
            raw_feat = self.backbone(x_bt[:, t])
            d_t = self.aggregator(raw_feat)   # [B,D]
            descs.append(d_t)
        return torch.stack(descs, dim=1)      # [B,T,D]