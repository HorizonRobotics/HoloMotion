"""DAgger with learner prefixes followed by continuous teacher trajectory labels.

For simulators without bit-exact state rewind, teacher takeover ends each learner
prefix. A new physical episode starts after the H-step teacher branch. This
avoids mixing future learner states with teacher-action labels, without claiming
that opaque GPU simulator state was cloned/restored.
"""
from collections import deque
import copy
import numpy as np
import torch
from holomotion.src.data.rollout.windows import MODES
from holomotion.src.data.rollout.windows import mask_commands


class TakeoverDAgger:
    def __init__(self, count, contract, student, *, solver_steps=8, prefix_min=10, prefix_max=100, seed=0, mode_weights=None, teacher_future_steps=None, student_conditioning="posterior"):
        if prefix_min < 1 or prefix_max < prefix_min:
            raise ValueError("Invalid learner prefix range")
        self.count, self.contract, self.student = count, contract, student.eval()
        self.solver_steps = solver_steps
        self.teacher_future_steps = contract.horizon if teacher_future_steps is None else teacher_future_steps
        if type(self.teacher_future_steps) is not int or self.teacher_future_steps < contract.horizon:
            raise ValueError("Teacher continuation must cover the student prediction horizon")
        self.prefix_min, self.prefix_max = prefix_min, prefix_max
        self.time_sparse = getattr(getattr(student, "config", None), "architecture", None) == "sparse_moe_flow"
        if student_conditioning not in ("prior", "posterior") or (student_conditioning == "prior" and not self.time_sparse):
            raise ValueError("Prior-only DAgger requires a sparse Flow student")
        self.student_conditioning = student_conditioning
        if self.time_sparse:
            from holomotion.src.core.representation.sparse_goals import sparse_mode_weights
            mode_weights = sparse_mode_weights(mode_weights)
        self.mode_weights = dict(mode_weights or {mode: 1.0 for mode in MODES})
        if set(self.mode_weights) - set(MODES) or not self.mode_weights:
            raise ValueError("Unknown or empty DAgger mask distribution")
        weights = np.asarray(list(self.mode_weights.values()), dtype=float)
        if not np.isfinite(weights).all() or (weights < 0).any() or not (weights > 0).any():
            raise ValueError("Invalid DAgger mask weights")
        self.rng = np.random.default_rng(seed)
        self.history = [deque(maxlen=contract.history_steps) for _ in range(count)]
        self.tail = [deque(maxlen=contract.history_steps - 1) for _ in range(count)]
        self.audit = [[] for _ in range(count)]
        self.branch = [[] for _ in range(count)]
        self.phase = ["learner"] * count
        self.modes = [None] * count
        self.prefix_targets = self.rng.integers(prefix_min, prefix_max + 1, size=count)
        self.learner_steps = np.zeros(count, dtype=int)
        self.future_steps = np.zeros(count, dtype=int)
        self.student_selected = np.zeros(count, dtype=bool)
        self.total_student_steps = 0
        self.device_history = None

    def reset(self, indices):
        for i in indices:
            self.history[i].clear()
            self.tail[i].clear()
            self.audit[i] = []
            self.branch[i] = []
            self.phase[i] = "learner"
            self.modes[i] = None
            self.prefix_targets[i] = self.rng.integers(self.prefix_min, self.prefix_max + 1)
            self.learner_steps[i] = self.future_steps[i] = 0
            self.student_selected[i] = False

    def plan(self, current, eligible, active=None, *, device_current=None):
        """Teacher always observes actual states; return actions to physically execute."""
        active = np.ones(self.count, dtype=bool) if active is None else np.asarray(active, dtype=bool)
        use_device = device_current is not None
        actions = device_current["teacher_action"].clone() if use_device else current["teacher_action"].copy()
        if use_device:
            proprio = device_current["proprio"]
            if self.device_history is None:
                self.device_history = proprio.new_zeros((self.count, self.contract.history_steps, self.contract.proprio_dim))
            self.device_history = torch.roll(self.device_history, -1, dims=1)
            self.device_history[:, -1].copy_(proprio)
        self.student_selected[:] = False
        selection, commands, histories = [], [], []
        for i in range(self.count):
            self.history[i].append(current["proprio"][i].copy())
            if not active[i] or len(self.history[i]) < self.contract.history_steps:
                continue
            if self.phase[i] == "learner" and self.learner_steps[i] >= self.prefix_targets[i]:
                self.phase[i] = "teacher"
                self.branch[i] = copy.deepcopy(list(self.tail[i]))
            if self.phase[i] == "teacher":
                continue
            modes = [m for m, weight in self.mode_weights.items()
                     if weight > 0 and (m != "Pelvis-1" or bool(eligible[i]))]
            if not modes:
                raise ValueError("No admissible DAgger mask for this reference window")
            if self.modes[i] not in modes:
                probabilities = np.asarray([self.mode_weights[m] for m in modes], dtype=float)
                self.modes[i] = str(self.rng.choice(modes, p=probabilities / probabilities.sum()))
            mode = self.modes[i]
            if not use_device:
                if not self.time_sparse:
                    commands.append(mask_commands(current["command_values"][i], current["command_offsets"][i], current["command_valid"][i], mode, locomotion_eligible=bool(eligible[i]), reference_height=float(current["reference_height"][i])))
                histories.append(np.stack(self.history[i]))
            selection.append(i)
        if selection:
            device = next(self.student.parameters()).device
            with torch.no_grad():
                if self.time_sparse:
                    from holomotion.src.core.representation.sparse_goals import pack_goals_tensor
                    indices = torch.as_tensor(selection, device=device)
                    def selected(name):
                        if use_device:
                            return device_current[name].index_select(0, indices).float()
                        return torch.as_tensor(current[name][selection], device=device, dtype=torch.float32)
                    masks = torch.zeros(len(selection), self.contract.num_links, device=device)
                    for row, index in enumerate(selection):
                        masks[row, MODES[self.modes[index]]] = 1
                    prior = pack_goals_tensor(selected("sparse_prior_values"),
                        selected("sparse_offsets"), selected("sparse_valid"), masks,
                        selected("sparse_visible"))
                    history = (self.device_history.index_select(0, indices) if use_device else
                               torch.as_tensor(np.stack(histories), device=device))
                    if self.student_conditioning == "prior":
                        prediction = self.student.sample(history, prior, steps=self.solver_steps, posterior=False)
                    else:
                        posterior_masks = (torch.ones_like(masks)
                                           if self.student.config.posterior_uses_full_body else masks)
                        dense = pack_goals_tensor(selected("sparse_dense_values"),
                            torch.arange(1, 6, device=device).expand(len(selection), -1),
                            selected("sparse_dense_valid"), posterior_masks)
                        prediction = self.student.sample(history, dense, prior_commands=prior,
                            latent_noise=selected("sparse_noise"), steps=self.solver_steps, posterior=True)
                    if use_device:
                        actions[indices] = prediction[:, 0, self.contract.state_dim:]
                    else:
                        actions[selection] = prediction[:, 0, self.contract.state_dim:].cpu().numpy()
                elif use_device:
                    indices = torch.as_tensor(selection, device=device)
                    raw = device_current["command_values"].index_select(0, indices).float()
                    valid = device_current["command_valid"].index_select(0, indices).float().unsqueeze(-1)
                    mode_mask = np.zeros((len(selection), self.contract.num_links), np.float32)
                    for row, index in enumerate(selection):
                        mode_mask[row, MODES[self.modes[index]]] = 1
                    mask = torch.as_tensor(mode_mask, device=device)[:, None, :] * valid
                    hidden = torch.where(mask[..., None] > 0, raw, 0).flatten(2)
                    offsets = device_current["command_offsets"].index_select(0, indices).float().unsqueeze(-1)
                    height = device_current["reference_height"].index_select(0, indices).float()[:, None, None]
                    command_tensor = torch.cat((hidden, mask, offsets, valid, height * mask[:, :, :1]), -1)
                    prediction = self.student.sample(self.device_history.index_select(0, indices), command_tensor, steps=self.solver_steps)
                    actions[indices] = prediction[:, 0, self.contract.state_dim:]
                else:
                    prediction = self.student.sample(torch.as_tensor(np.stack(histories), device=device), torch.as_tensor(np.stack(commands), device=device), steps=self.solver_steps)
                    actions[selection] = prediction[:, 0, self.contract.state_dim:].cpu().numpy()
            self.student_selected[selection] = True
        return actions

    def append(self, index, record, *, ended):
        """Return a complete branch only if H consecutive teacher steps succeeded."""
        i = index
        self.audit[i].append(copy.deepcopy(record))
        if self.student_selected[i]:
            self.learner_steps[i] += 1
            self.total_student_steps += 1
        complete = False
        if self.phase[i] == "teacher":
            self.branch[i].append(copy.deepcopy(record))
            self.future_steps[i] += 1
            complete = self.future_steps[i] == self.teacher_future_steps and not ended
        self.tail[i].append(copy.deepcopy(record))
        if ended:
            return None, True
        if complete:
            expected = self.contract.history_steps - 1 + self.teacher_future_steps
            if len(self.branch[i]) != expected:
                raise RuntimeError("DAgger branch history/future alignment failed")
            result = copy.deepcopy(self.branch[i])
            result[-1]["truncated"] = True
            return result, True
        return None, False
