import jittor as jt


class Adagrad(jt.optim.Optimizer):
    """Jittor implementation of Adagrad optimizer."""
    def __init__(self, params, lr=0.01, weight_decay=0, eps=1e-10):
        super().__init__(params, lr)
        self.weight_decay = weight_decay
        self.eps = eps
        # Initialize accumulator for each parameter group
        for pg in self.param_groups:
            pg['sum'] = [jt.zeros(p.shape) for p in pg['params']]

    def step(self, loss=None):
        if loss is not None:
            self.pre_step(loss)
        for pg in self.param_groups:
            lr = pg.get('lr', self.lr)
            for i, (p, g) in enumerate(zip(pg['params'], pg['grads'])):
                if p.is_stop_grad(): continue
                if self.weight_decay != 0:
                    g = g + self.weight_decay * p
                # .update() 会立即执行计算并更新变量，不会让计算图累积增长
                pg['sum'][i].update(pg['sum'][i] + g * g)
                std = jt.sqrt(pg['sum'][i]) + self.eps
                p.update(p - lr * g / std)
        self.post_step()