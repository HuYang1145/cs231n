import numpy as np

"""
此文件实现了用于训练神经网络的各种常见的一阶更新规则。每个更新规则都接受当前权重以及损失相对于这些权重的梯度，
并生成下一组权重。每个更新规则都具有相同的接口：
def update(w, dw, config=None):  # 定义一个名为 update 的函数，接受三个参数：w、dw 和
输入：
- w：一个 numpy 数组，给出当前权重。
- dw：一个与 w 形状相同的 numpy 数组，给出关于 w 的损失梯度。
- config：一个字典，包含诸如学习率、动量等超参数值。如果更新规则需要在多次迭代中缓存值，
则 config 还会包含这些缓存值。
返回值：
- next_w：更新后的下一个点。
- config：要传递给更新规则下一次迭代的配置字典。
注意：对于大多数更新规则，默认的学习率可能效果不佳；
然而，其他超参数的默认值对于各种不同的问题应该都能很好地发挥作用。
为了提高效率，更新规则可能会就地更新，修改 w 并将 next_w 设为 w。
"""


def sgd(w, dw, config=None):
    """
    Performs vanilla stochastic gradient descent.

    config format:
    - learning_rate: Scalar learning rate.
    """
    if config is None:
        config = {}
    config.setdefault("learning_rate", 1e-2)

    w -= config["learning_rate"] * dw
    return w, config


def sgd_momentum(w, dw, config=None):
    """
    Performs stochastic gradient descent with momentum.

    config format:
    - learning_rate: Scalar learning rate.
    - momentum: Scalar between 0 and 1 giving the momentum value.
      Setting momentum = 0 reduces to sgd.
    - velocity: A numpy array of the same shape as w and dw used to store a
      moving average of the gradients.
    """
    if config is None:
        config = {}
    config.setdefault("learning_rate", 1e-2)
    config.setdefault("momentum", 0.9)
    v = config.get("velocity", np.zeros_like(w))

    next_w = None
    ###########################################################################
    # TODO: Implement the momentum update formula. Store the updated value in #
    # the next_w variable. You should also use and update the velocity v.     #
    ###########################################################################
    # --- 解释 ---
    # 1. 从 config 字典中获取超参数
    lr = config["learning_rate"] # 学习率 (e.g., 1e-2)
    mu = config["momentum"]      # 动量 (e.g., 0.9)
    # v 已经在上面被获取 (v_{t-1}, 即上一次的速度)

    # 2. 计算速度 v (Momentum 公式)
    #    v_t = mu * v_{t-1} - learning_rate * dw
    #    我们把上一次的速度 v 乘以“动量因子” mu (让它衰减一点),
    #    然后减去当前梯度 dw 提供的“加速度” (乘以学习率 lr)。
    v = mu * v - lr * dw

    # 3. 更新权重
    #    w_t+1 = w_t + v_t
    #    我们用当前的速度 v_t 来更新权重 w_t。
    next_w = w + v

    # 4. (在函数末尾) 将新速度 v_t 存回 config 中，供下一次迭代使用
    #    config["velocity"] = v  (这行代码已在下面提供)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    config["velocity"] = v

    return next_w, config


def rmsprop(w, dw, config=None):
    """
    Uses the RMSProp update rule, which uses a moving average of squared
    gradient values to set adaptive per-parameter learning rates.

    config format:
    - learning_rate: Scalar learning rate.
    - decay_rate: Scalar between 0 and 1 giving the decay rate for the squared
      gradient cache.
    - epsilon: Small scalar used for smoothing to avoid dividing by zero.
    - cache: Moving average of second moments of gradients.
    """
    if config is None:
        config = {}
    config.setdefault("learning_rate", 1e-2)
    config.setdefault("decay_rate", 0.99)
    config.setdefault("epsilon", 1e-8)
    config.setdefault("cache", np.zeros_like(w))

    next_w = None
    ###########################################################################
    # TODO: Implement the RMSprop update formula, storing the next value of w #
    # in the next_w variable. Don't forget to update cache value stored in    #
    # config['cache'].                                                        #
    ###########################################################################
    # --- 解释 ---
    # 1. 从 config 字典中获取超参数
    lr = config["learning_rate"]     # 学习率
    decay_rate = config["decay_rate"] # 衰减率 (e.g., 0.99)
    epsilon = config["epsilon"]      # 防止除以零的平滑项 (e.g., 1e-8)
    cache = config["cache"]          # 历史平方梯度的移动平均 (cache_{t-1})
    
    # 2. 更新 cache (平方梯度的指数加权移动平均)
    #    cache_t = decay_rate * cache_{t-1} + (1 - decay_rate) * (dw * dw)
    #    (dw**2) 是逐元素平方
    cache = decay_rate * cache + (1 - decay_rate) * (dw**2)
    
    # 3. 计算权重的更新
    #    w_t+1 = w_t - learning_rate * dw / (sqrt(cache_t) + epsilon)
    #    我们用梯度 dw 除以历史平方梯度的平方根，
    #    这相当于对梯度大的参数使用小学习率，对梯度小的参数使用大学习率。
    update_step = lr * dw / (np.sqrt(cache) + epsilon)
    next_w = w - update_step
    
    # 4. (在函数末尾) 将新 cache 存回 config
    #    config["cache"] = cache (这行代码需要在函数末尾自己添加)
    #    (哦，不，rmsprop 没有在下面提供，我必须在这里更新它)
    config["cache"] = cache
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################

    return next_w, config


def adam(w, dw, config=None):
    """
    Uses the Adam update rule, which incorporates moving averages of both the
    gradient and its square and a bias correction term.

    config format:
    - learning_rate: Scalar learning rate.
    - beta1: Decay rate for moving average of first moment of gradient.
    - beta2: Decay rate for moving average of second moment of gradient.
    - epsilon: Small scalar used for smoothing to avoid dividing by zero.
    - m: Moving average of gradient.
    - v: Moving average of squared gradient.
    - t: Iteration number.
    """
    if config is None:
        config = {}
    config.setdefault("learning_rate", 1e-3)
    config.setdefault("beta1", 0.9)
    config.setdefault("beta2", 0.999)
    config.setdefault("epsilon", 1e-8)
    config.setdefault("m", np.zeros_like(w))
    config.setdefault("v", np.zeros_like(w))
    config.setdefault("t", 0)

    next_w = None
    ###########################################################################
    # TODO: Implement the Adam update formula, storing the next value of w in #
    # the next_w variable. Don't forget to update the m, v, and t variables   #
    # stored in config.                                                       #
    #                                                                         #
    # NOTE: In order to match the reference output, please modify t _before_  #
    # using it in any calculations.                                           #
    ###########################################################################
    # --- 解释 ---
    # 1. 从 config 字典中获取超参数和状态
    lr = config["learning_rate"] # 学习率
    beta1 = config["beta1"]      # 动量项的衰减率 (e.g., 0.9)
    beta2 = config["beta2"]      # 平方梯度项的衰减率 (e.g., 0.999)
    epsilon = config["epsilon"]  # 平滑项
    m = config["m"]              # 梯度的一阶矩估计 (m_{t-1})
    v = config["v"]              # 梯度的二阶矩估计 (v_{t-1})
    t = config["t"]              # 迭代次数 (t-1)

    # 2. 增加迭代次数 (t = t + 1)
    #    NOTE: 必须在所有计算之前更新 t
    t += 1
    
    # 3. 更新一阶矩估计 (动量项)
    #    m_t = beta1 * m_{t-1} + (1 - beta1) * dw
    m = beta1 * m + (1 - beta1) * dw
    
    # 4. 更新二阶矩估计 (RMSProp项)
    #    v_t = beta2 * v_{t-1} + (1 - beta2) * (dw * dw)
    v = beta2 * v + (1 - beta2) * (dw**2)
    
    # 5. 计算偏差修正后的一阶矩 (Bias correction for m)
    #    m_hat_t = m_t / (1 - beta1^t)
    #    (beta1**t) 是 beta1 的 t 次幂
    m_hat = m / (1 - beta1**t)
    
    # 6. 计算偏差修正后的二阶矩 (Bias correction for v)
    #    v_hat_t = v_t / (1 - beta2^t)
    v_hat = v / (1 - beta2**t)
    
    # 7. 计算最终的权重更新
    #    w_t+1 = w_t - learning_rate * m_hat_t / (sqrt(v_hat_t) + epsilon)
    update_step = lr * m_hat / (np.sqrt(v_hat) + epsilon)
    next_w = w - update_step
    
    # 8. (在函数末尾) 将更新后的状态 m, v, t 存回 config
    #    (这三行代码也需要在函数末尾自己添加)
    config["m"] = m
    config["v"] = v
    config["t"] = t
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################

    return next_w, config
