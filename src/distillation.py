"""Temperature-scaled teacher-to-student logit distillation."""
from __future__ import annotations

from torch.nn import functional as F


def kd_loss(student_logits, teacher_logits, labels, temperature=4., alpha=.5):
    if temperature <= 0 or not 0 <= alpha <= 1:
        raise ValueError("Require T > 0 and alpha in [0,1]")
    hard = F.cross_entropy(student_logits, labels)
    soft = F.kl_div(F.log_softmax(student_logits / temperature, dim=1),
                    F.softmax(teacher_logits.detach() / temperature, dim=1), reduction="batchmean")
    return (1 - alpha) * hard + alpha * temperature ** 2 * soft
