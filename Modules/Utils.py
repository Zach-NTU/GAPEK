from time import sleep as slp


def next_iter(t=5):
    slp(0.01 * t)


class LRAdjuster:
    def __init__(self, lr):
        self.initial_learning_rate = lr

    def _adjust_learning_rate(self, r2):
        if r2 <= -30:
            return self.initial_learning_rate
        elif r2 <= -1:
            return self.initial_learning_rate * 0.5
        elif r2 <= 0.65:
            return self.initial_learning_rate * 0.3
        else:
            return self.initial_learning_rate * 0.15

    def adjust_learning_rate_on_opt(self, opt, r2, alarm=True):
        for param_group in opt.param_groups:
            old = param_group["lr"]
            param_group["lr"] = self._adjust_learning_rate(r2)
            new = param_group["lr"]
            if alarm:
                if new != old:
                    print("学习率变更为%f" % new)
                    alarm = False

