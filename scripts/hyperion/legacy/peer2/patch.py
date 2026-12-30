from pathlib import Path
p=Path('verl/trainer/ppo/ray_trainer.py')
s=p.read_text()
a=s.index('        english_by_group = defaultdict',s.index('    def _maybe_build_self_distillation_batch'))
b=s.index('        def _build_teacher_message',a)
s=s[:a]+'''        from verl.peer2 import choose_peer
        success_mask = reward_tensor.sum(-1) >= self_distillation_cfg.success_reward_threshold
        successes = success_mask.tolist()
        predictions = (reward_extra_infos_dict or {}).get("pred", [None] * batch_size)
        demonstrations = []
        feedback_used = [False] * batch_size
        for i, correct in enumerate(successes):
            j = choose_peer(i, correct, group_ids, language_codes, success_by_uid)
            demonstrations.append((response_texts[j], True, j) if j is not None else (None, False, None))
            if correct and j is None and predictions[i] is not None and str(predictions[i]).strip():
                feedback_list[i] = f"Verified final answer: {predictions[i]}. Derive the solution independently."
                feedback_used[i] = True

'''+s[b:]
a=s.index('        if grpo_mask is not None:',s.index('        def _build_teacher_message'))
b=s.index('        tensors = {',a)
s=s[:a]+'''        metrics["peer2/answer_only_fraction"] = sum(feedback_used) / batch_size
        metrics["peer2/forward_fraction"] = (success_mask.float() * self_distillation_mask).mean().item()
        metrics["peer2/reverse_fraction"] = ((~success_mask).float() * self_distillation_mask).mean().item()
'''+s[b:]
s=s.replace('        if grpo_mask is not None:\n            tensors["grpo_success_mask"] = grpo_mask.to(device)','        tensors["peer_success"] = success_mask.to(device)')
s=s.replace('        batch.meta_info["multi_turn"] = rollout_config.multi_turn.enable','        batch.meta_info["peer_step"] = self.global_steps\n        batch.meta_info["multi_turn"] = rollout_config.multi_turn.enable')
p.write_text(s)
p=Path('verl/workers/fsdp_workers.py')
s=p.read_text()
build=s[s.index('            self.ref_module_fsdp = self._build_model_optimizer'):s.index('            OmegaConf.set_struct(self.config.ref, True)',s.index('            self.ref_module_fsdp = self._build_model_optimizer'))]
a=s.index('                        self.actor.teacher_module = self.ref_module_fsdp')
b=s.index('self.actor.teacher_module.eval()',a)+len('self.actor.teacher_module.eval()')
s=s[:a]+'\n'.join(' '*12+l.replace('self.ref_module_fsdp =','self.actor.teacher_module =') for l in build.splitlines())+'\n                        self.actor.teacher_module.eval()'+s[b:]
p.write_text(s)
p=Path('verl/workers/actor/dp_actor.py')
s=p.read_text().replace('                "self_distillation_mask",','                "self_distillation_mask",\n                "peer_success",').replace('                                self_distillation_mask=self_distillation_mask,','                                self_distillation_mask=self_distillation_mask,\n                                peer_success=model_inputs["peer_success"],')
s=s.replace('            self._update_teacher()', '''            from verl.peer2 import refresh
            with torch.no_grad():
                synced = refresh(self.teacher_module, self.actor_module, data.meta_info["peer_step"])
            append_to_dict(metrics, {"peer2/teacher_updated": float(synced)})''')
p.write_text(s)
p=Path('verl/trainer/ppo/core_algos.py')
s=p.read_text().replace('    self_distillation_mask: Optional[torch.Tensor] = None,','    self_distillation_mask: Optional[torch.Tensor] = None,\n    peer_success: Optional[torch.Tensor] = None,')
s=s.replace('        if self_distillation_config.alpha == 0.0:', '''        if peer_success is not None:
            # F.kl_div(input, target) computes KL(target || input).
            forward = peer_success[:, None, None]
            kl_loss = F.kl_div(
                torch.where(forward, student_distill_log_probs, teacher_distill_log_probs),
                torch.where(forward, teacher_distill_log_probs, student_distill_log_probs),
                reduction="none", log_target=True,
            )
        elif self_distillation_config.alpha == 0.0:''')
p.write_text(s)
