from builtins import range
import numpy as np


def affine_forward(x, w, b):
    """Computes the forward pass for an affine (fully connected) layer.

    The input x has shape (N, d_1, ..., d_k) and contains a minibatch of N
    examples, where each example x[i] has shape (d_1, ..., d_k). We will
    reshape each input into a vector of dimension D = d_1 * ... * d_k, and
    then transform it to an output vector of dimension M.

    Inputs:
    - x: A numpy array containing input data, of shape (N, d_1, ..., d_k)
    - w: A numpy array of weights, of shape (D, M)
    - b: A numpy array of biases, of shape (M,)

    Returns a tuple of:
    - out: output, of shape (N, M)
    - cache: (x, w, b)
    """
    out = None
    ###########################################################################
    # TODO: Copy over your solution from Assignment 1.                        #
    ###########################################################################
    # 1. 将输入 x 重塑 (reshape) 为一个 (N, D) 的 2D 矩阵
    #    x.shape[0] 是 N (批量大小)
    #    -1 是一个“通配符”，让 numpy 自动计算剩余所有维度的乘积 (D = d_1 * ... * d_k)
    x_reshaped = x.reshape(x.shape[0], -1)
    
    # 2. 执行核心计算: out = X_reshaped * W + b
    #    (N, D) dot (D, M) --> (N, M)
    #    (N, M) + (M,)     --> (N, M) (利用 numpy 的广播机制)
    out = x_reshaped.dot(w) + b 
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    cache = (x, w, b)
    return out, cache


def affine_backward(dout, cache):
    """Computes the backward pass for an affine (fully connected) layer.

    Inputs:
    - dout: Upstream derivative, of shape (N, M)
    - cache: Tuple of:
      - x: Input data, of shape (N, d_1, ... d_k)
      - w: Weights, of shape (D, M)
      - b: Biases, of shape (M,)

    Returns a tuple of:
    - dx: Gradient with respect to x, of shape (N, d1, ..., d_k)
    - dw: Gradient with respect to w, of shape (D, M)
    - db: Gradient with respect to b, of shape (M,)
    """
    x, w, b = cache
    dx, dw, db = None, None, None
    ###########################################################################
    # TODO: Copy over your solution from Assignment 1.                        #
    ###########################################################################
    # --- 解释 ---
    #这里有个dx就是softmax函数计算出的梯度，
    #cache就是前向传播时第二层保存的h1,w2,b2
    
    # 前向传播 (affine_forward) 的公式是:
    # 1. x_reshaped = x.reshape(N, -1)  (形状 N, D)
    # 2. out = x_reshaped.dot(w) + b      (形状 N, M)
    # 我们现在要反向传播，从 out 开始，计算梯度。
    # 我们收到的上游梯度是 dout (即 dL/dout)，形状为 (N, M)

    # 1. 计算 db (对偏置 b 的梯度): dL/db
    #    前向: out = ... + b
    #    b (M,) 被“广播”到 (N, M) 矩阵的每一行。
    #    反向: 我们需要把 dout (N, M) 在 N 维度（axis=0）上求和，
    #          把所有 N 个样本的梯度“加回去”，还原成 b 的原始形状 (M,)。
    db = np.sum(dout, axis=0)

    # 2. 计算 dw (对权重 w 的梯度): dL/dw
    #    前向: out = x_reshaped.dot(w) + ...
    #    根据矩阵求导法则，dL/dw = (dL/dout) * (dout/dw)
    #    (dL/dw) = (x_reshaped 的转置) dot (dout)
    #    形状检查: (D, N) dot (N, M) --> (D, M)。这正是 w 的形状。
    #
    #    我们首先需要和前向传播时一样的 x_reshaped。
    x_reshaped = x.reshape(x.shape[0], -1)
    dw = x_reshaped.T.dot(dout)

    # 3. 计算 dx (对输入 x 的梯度): dL/dx
    #    前向: out = x_reshaped.dot(w) + ...
    #    根据矩阵求导法则，dL/dx_reshaped = (dL/dout) * (dout/dx_reshaped)
    #    (dL/dx_reshaped) = (dout) dot (w 的转置)
    #    形状检查: (N, M) dot (M, D) --> (N, D)。这正是 x_reshaped 的形状。
    dx_reshaped = dout.dot(w.T)
    
    # 4. 还原 dx 的形状
    #    我们计算出的是 dL/dx_reshaped (形状 N, D)，
    #    但函数必须返回 dL/dx，其形状与原始输入 x (N, d1, ..., dk) 相同。
    #    我们只需要把梯度“reshape”回 x 的原始形状。
    dx = dx_reshaped.reshape(x.shape)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx, dw, db


def relu_forward(x):
    """Computes the forward pass for a layer of rectified linear units (ReLUs).

    Input:
    - x: Inputs, of any shape

    Returns a tuple of:
    - out: Output, of the same shape as x
    - cache: x
    """
    out = None
    ###########################################################################
    # TODO: Copy over your solution from Assignment 1.                        #
    ###########################################################################
    # ReLU 激活函数的数学定义是 f(x) = max(0, x)，引入非线性
    # 也就是说，所有负数都变成 0，所有非负数（0 和正数）保持不变。
    
    # numpy 的 np.maximum() 函数可以高效地完成这个任务。
    # 它会逐个元素地比较两个输入（这里是 0 和 矩阵 x），并返回较大的那个。
    out = np.maximum(0, x)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    cache = x
    return out, cache


def relu_backward(dout, cache):
    """Computes the backward pass for a layer of rectified linear units (ReLUs).

    Input:
    - dout: Upstream derivatives, of any shape
    - cache: Input x, of same shape as dout

    Returns:
    - dx: Gradient with respect to x
    """
    dx, x = None, cache
    ###########################################################################
    # TODO: Copy over your solution from Assignment 1.                        #
    ###########################################################################
    # 1. dout 是dh1，dh1代表relu的输出，也是第二层affine的输入
   
    # 我们来分析 ReLU 的导数 (local_gradient):
    # - 前向: out = max(0, x)
    # - 求导:
    #   - 如果 x > 0, out = x, 导数 (d_relu_out / dx) = 1
    #   - 如果 x <= 0, out = 0, 导数 (d_relu_out / dx) = 0
    #
    # 所以, dL/dx (即 dx) = dout * 1   (如果 x > 0)
    #                   = dout * 0   (如果 x <= 0)
    
    # 3. 实现:
    #    我们可以创建一个“掩码” (mask)，这个掩码在 x > 0 的地方为 1，在 x <= 0 的地方为 0。
    #    (x > 0) 会自动创建一个布尔(True/False)掩码。
    #    当 numpy 将布尔值与数字相乘时，True 会被当作 1, False 会被当作 0。
    #    因此，`dout * (x > 0)` 完美地实现了上述逻辑。
    
    dx = dout * (x > 0)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx


def softmax_loss(x, y):
    """Computes the loss and gradient for softmax classification.

    Inputs:
    - x: Input data, of shape (N, C) where x[i, j] is the score for the jth
      class for the ith input.
    - y: Vector of labels, of shape (N,) where y[i] is the label for x[i] and
      0 <= y[i] < C

    Returns a tuple of:
    - loss: Scalar giving the loss
    - dx: Gradient of the loss with respect to x
    """
    loss, dx = None, None

    ###########################################################################
    # TODO: Copy over your solution from Assignment 1.                        #
    ###########################################################################
    # N 是批量大小
    N = x.shape[0]
    
    # --- 1. 计算 Loss ---
    
    # 1a. 数值稳定性处理
    #    (注意: 我们直接用 x, 因为 x 就是 scores)
    shifted_scores = x - np.max(x, axis=1, keepdims=True)
    
    # 1b. 计算 e 的次幂
    exp_scores = np.exp(shifted_scores)
    
    # 1c. 计算分母: sum(e^x_i)
    sum_exp_scores = np.sum(exp_scores, axis=1, keepdims=True)
    
    # 1d. 计算概率 (Softmax P_ij)
    probs = exp_scores / sum_exp_scores # shape (N, C)
    
    # 1e. 计算损失 (Loss): 负对数似然 (Negative Log Likelihood)
    correct_class_probs = probs[np.arange(N), y]
    
    # 1f. 计算总损失 (平均)
    loss = np.sum(-np.log(correct_class_probs)) / N
    
    
    # --- 2. 计算 Gradient (dx) ---
    #    (目标: 计算 dL/dx, 也就是 dL/dscores)
    
    # 2a. 我们先复制概率矩阵
    #    这就是你的旧代码 里的 grad_scores
    dx = probs.copy()
    
    # 2b. 对于每个样本 i，在正确类别 y[i] 的位置上减去 1
    #     这就实现了 (P_yi - 1)
    dx[np.arange(N), y] -= 1
    
    # 2c. 平均梯度 (因为 loss 除以了 N)
    dx = dx / N
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return loss, dx


def batchnorm_forward(x, gamma, beta, bn_param):
    """Forward pass for batch normalization.

    During training the sample mean and (uncorrected) sample variance are
    computed from minibatch statistics and used to normalize the incoming data.
    During training we also keep an exponentially decaying running mean of the
    mean and variance of each feature, and these averages are used to normalize
    data at test-time.

    At each timestep we update the running averages for mean and variance using
    an exponential decay based on the momentum parameter:

    running_mean = momentum * running_mean + (1 - momentum) * sample_mean
    running_var = momentum * running_var + (1 - momentum) * sample_var

    Note that the batch normalization paper suggests a different test-time
    behavior: they compute sample mean and variance for each feature using a
    large number of training images rather than using a running average. For
    this implementation we have chosen to use running averages instead since
    they do not require an additional estimation step; the torch7
    implementation of batch normalization also uses running averages.

    Input:
    - x: Data of shape (N, D)
    - gamma: Scale parameter of shape (D,)
    - beta: Shift paremeter of shape (D,)
    - bn_param: Dictionary with the following keys:
      - mode: 'train' or 'test'; required
      - eps: Constant for numeric stability
      - momentum: Constant for running mean / variance.
      - running_mean: Array of shape (D,) giving running mean of features
      - running_var Array of shape (D,) giving running variance of features

    Returns a tuple of:
    - out: of shape (N, D)
    - cache: A tuple of values needed in the backward pass
    """
    mode = bn_param["mode"]
    eps = bn_param.get("eps", 1e-5)
    momentum = bn_param.get("momentum", 0.9)

    N, D = x.shape
    running_mean = bn_param.get("running_mean", np.zeros(D, dtype=x.dtype))
    running_var = bn_param.get("running_var", np.zeros(D, dtype=x.dtype))

    out, cache = None, None
    if mode == "train":
        #######################################################################
        # TODO: Implement the training-time forward pass for batch norm.      #
        # Use minibatch statistics to compute the mean and variance, use      #
        # these statistics to normalize the incoming data, and scale and      #
        # shift the normalized data using gamma and beta.                     #
        #                                                                     #
        # You should store the output in the variable out. Any intermediates  #
        # that you need for the backward pass should be stored in the cache   #
        # variable.                                                           #
        #                                                                     #
        # You should also use your computed sample mean and variance together #
        # with the momentum variable to update the running mean and running   #
        # variance, storing your result in the running_mean and running_var   #
        # variables.                                                          #
        #                                                                     #
        # Note that though you should be keeping track of the running         #
        # variance, you should normalize the data based on the standard       #
        # deviation (square root of variance) instead!                        #
        # Referencing the original paper (https://arxiv.org/abs/1502.03167)   #
        # might prove to be helpful.                                          #
        #######################################################################
        # --- 训练模式 ---
        # 批量归一化 (BN) 的论文 (https://arxiv.org/abs/1502.03167)
        # 步骤 1: 计算小批量均值 (sample mean)
        # x (N, D) -> sample_mean (D,)
        sample_mean = np.mean(x, axis=0)

        # 步骤 2: 计算小批量方差 (sample variance)
        # x (N, D) -> sample_var (D,)
        sample_var = np.var(x, axis=0)

        # 步骤 3: 标准化 (Normalize)
        # x_hat = (x - sample_mean) / sqrt(sample_var + eps)
        x_minus_mean = x - sample_mean
        var_plus_eps = sample_var + eps
        std_dev = np.sqrt(var_plus_eps)
        inv_std_dev = 1.0 / std_dev
        x_hat = x_minus_mean * inv_std_dev

        # 步骤 4: 缩放 (Scale) 和 位移 (Shift)
        # out = gamma * x_hat + beta
        out = gamma * x_hat + beta

        # 步骤 5: 更新运行均值 (Running Mean) 和 运行方差 (Running Variance)
        # 这两个值将在“测试模式”下使用
        running_mean = momentum * running_mean + (1 - momentum) * sample_mean
        running_var = momentum * running_var + (1 - momentum) * sample_var

        # 步骤 6: 存储反向传播所需的缓存
        # 我们需要几乎所有的中间变量
        cache = (x, sample_mean, sample_var, eps,
                 x_minus_mean, std_dev, inv_std_dev, x_hat,
                 gamma)
        #######################################################################
        #                           END OF YOUR CODE                          #
        #######################################################################
    elif mode == "test":
        #######################################################################
        # TODO: Implement the test-time forward pass for batch normalization. #
        # Use the running mean and variance to normalize the incoming data,   #
        # then scale and shift the normalized data using gamma and beta.      #
        # Store the result in the out variable.                               #
        #######################################################################
        # --- 测试模式 ---
        # 1. 使用“训练”时累积的 running_mean 和 running_var 来标准化
        x_hat = (x - running_mean) / (np.sqrt(running_var + eps))
        
        # 2. 缩放 (Scale) 和 位移 (Shift)
        out = gamma * x_hat + beta
        
        # 3. 测试模式下没有缓存
        cache = None
        #######################################################################
        #                          END OF YOUR CODE                           #
        #######################################################################
    else:
        raise ValueError('Invalid forward batchnorm mode "%s"' % mode)

    # Store the updated running means back into bn_param
    bn_param["running_mean"] = running_mean
    bn_param["running_var"] = running_var

    return out, cache


def batchnorm_backward(dout, cache):
    """Backward pass for batch normalization.

    For this implementation, you should write out a computation graph for
    batch normalization on paper and propagate gradients backward through
    intermediate nodes.

    Inputs:
    - dout: Upstream derivatives, of shape (N, D)
    - cache: Variable of intermediates from batchnorm_forward.

    Returns a tuple of:
    - dx: Gradient with respect to inputs x, of shape (N, D)
    - dgamma: Gradient with respect to scale parameter gamma, of shape (D,)
    - dbeta: Gradient with respect to shift parameter beta, of shape (D,)
    """
    dx, dgamma, dbeta = None, None, None
    ###########################################################################
    # TODO: Implement the backward pass for batch normalization. Store the    #
    # results in the dx, dgamma, and dbeta variables.                         #
    # Referencing the original paper (https://arxiv.org/abs/1502.03167)       #
    # might prove to be helpful.                                              #
    ###########################################################################
    # --- 反向传播 ---
    # 1. 解包 (Unpack) 缓存
    # (x, sample_mean, sample_var, eps,
    #  x_minus_mean, std_dev, inv_std_dev, x_hat,
    #  gamma) = cache
    (x, mu, var, eps, x_mu, std, inv_std, x_hat, gamma) = cache
    N, D = dout.shape

    # 2. 推导 dbeta (dL/dbeta)
    #    前向: out = ... + beta
    #    dbeta (D,) 是 dout (N, D) 沿着 N 轴求和
    dbeta = np.sum(dout, axis=0)

    # 3. 推导 dgamma (dL/dgamma)
    #    前向: out = gamma * x_hat + ...
    #    dgamma (D,) 是 dout * x_hat (N, D) 沿着 N 轴求和
    dgamma = np.sum(dout * x_hat, axis=0)

    # 4. 推导 dx_hat (dL/dx_hat)
    #    前向: out = gamma * x_hat + beta
    #    dx_hat (N, D) = dout * gamma
    dx_hat = dout * gamma

    # 5. 推导 dinv_std (dL/d(1/std))
    #    前向: x_hat = x_minus_mean * inv_std_dev
    dinv_std = np.sum(dx_hat * x_mu, axis=0) # (D,)

    # 6. 推导 dstd (dL/d(std))
    #    前向: inv_std_dev = 1 / std_dev
    #    d(1/y)/dy = -1/y^2
    dstd = dinv_std * (-1.0 / (std**2)) # (D,)

    # 7. 推导 dvar (dL/d(var))
    #    前向: std_dev = sqrt(var + eps)
    #    d(sqrt(y))/dy = 0.5 * (1/sqrt(y))
    dvar = dstd * 0.5 * (1.0 / std) # (D,)

    # 8. 推导 dx_mu_1 (dL/d(x-mu)) (分支 1: 来自 x_hat)
    #    前向: x_hat = x_minus_mean * inv_std_dev
    dx_mu_1 = dx_hat * inv_std # (N, D)

    # 9. 推导 dmu_1 (dL/d(mu)) (分支 1: 来自 var)
    #    前向: var = (1/N) * sum( (x-mu)^2 )
    #    dvar/d(x-mu) = (2/N) * (x-mu)
    dx_mu_2_inter = (2.0 / N) * x_mu # (N, D)
    dvar_inter = np.ones((N, D)) * dvar # (N, D)
    dx_mu_2 = dvar_inter * dx_mu_2_inter # (N, D)

    # 10. 合并 dx_mu (dL/d(x-mu))
    dx_mu = dx_mu_1 + dx_mu_2 # (N, D)

    # 11. 推导 dmu (dL/d(mu))
    #    前向: x_mu = x - mu
    #    d(x-mu)/d(mu) = -1
    dmu = np.sum(dx_mu * (-1), axis=0) # (D,)

    # 12. 推导 dx_1 (dL/dx) (分支 1: 来自 x_mu)
    #    前向: x_mu = x - mu
    #    d(x-mu)/dx = 1
    dx_1 = dx_mu # (N, D)

    # 13. 推导 dx_2 (dL/dx) (分支 2: 来自 mu)
    #    前向: mu = (1/N) * sum(x)
    #    d(mu)/dx = (1/N)
    dmu_inter = (1.0 / N) * np.ones((N, D)) # (N, D)
    dx_2 = dmu * dmu_inter # (N, D)

    # 14. 合并 dx (dL/dx)
    dx = dx_1 + dx_2
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################

    return dx, dgamma, dbeta


def batchnorm_backward_alt(dout, cache):
    """Alternative backward pass for batch normalization.

    For this implementation you should work out the derivatives for the batch
    normalizaton backward pass on paper and simplify as much as possible. You
    should be able to derive a simple expression for the backward pass.
    See the jupyter notebook for more hints.

    Note: This implementation should expect to receive the same cache variable
    as batchnorm_backward, but might not use all of the values in the cache.

    Inputs / outputs: Same as batchnorm_backward
    """
    dx, dgamma, dbeta = None, None, None
    ###########################################################################
    # TODO: Implement the backward pass for batch normalization. Store the    #
    # results in the dx, dgamma, and dbeta variables.                         #
    #                                                                         #
    # After computing the gradient with respect to the centered inputs, you   #
    # should be able to compute gradients with respect to the inputs in a     #
    # single statement; our implementation fits on a single 80-character line.#
    ###########################################################################
    # --- 替代反向传播 (Alternative Backward Pass) ---
    # 这是一个更简洁、数学上等效的实现
    
    # 1. 解包
    (x, mu, var, eps, x_mu, std, inv_std, x_hat, gamma) = cache
    N, D = dout.shape

    # 2. dgamma 和 dbeta (与上面完全相同)
    dbeta = np.sum(dout, axis=0)
    dgamma = np.sum(dout * x_hat, axis=0)

    # 3. 计算 dx (一步到位)
    # 论文中的公式 (https://arxiv.org/pdf/1502.03167.pdf, 公式 13)
    # 简化并重排后，dx 可以表示为：
    
    # 3a. dL/dx_hat
    dx_hat = dout * gamma
    
    # 3b. 计算 dx
    dx = (1.0 / N) * inv_std * (
        N * dx_hat
        - np.sum(dx_hat, axis=0)
        - x_hat * np.sum(dx_hat * x_hat, axis=0)
    )
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################

    return dx, dgamma, dbeta


def layernorm_forward(x, gamma, beta, ln_param):
    """Forward pass for layer normalization.

    During both training and test-time, the incoming data is normalized per data-point,
    before being scaled by gamma and beta parameters identical to that of batch normalization.

    Note that in contrast to batch normalization, the behavior during train and test-time for
    layer normalization are identical, and we do not need to keep track of running averages
    of any sort.

    Input:
    - x: Data of shape (N, D)
    - gamma: Scale parameter of shape (D,)
    - beta: Shift paremeter of shape (D,)
    - ln_param: Dictionary with the following keys:
        - eps: Constant for numeric stability

    Returns a tuple of:
    - out: of shape (N, D)
    - cache: A tuple of values needed in the backward pass
    """
    out, cache = None, None
    eps = ln_param.get("eps", 1e-5)
    ###########################################################################
    # TODO: Implement the training-time forward pass for layer norm.          #
    # Normalize the incoming data, and scale and  shift the normalized data   #
    #  using gamma and beta.                                                  #
    # HINT: this can be done by slightly modifying your training-time         #
    # implementation of  batch normalization, and inserting a line or two of  #
    # well-placed code. In particular, can you think of any matrix            #
    # transformations you could perform, that would enable you to copy over   #
    # the batch norm code and leave it almost unchanged?                      #
    ###########################################################################
    # LayerNorm 与 BatchNorm 几乎相同，
    # 唯一的区别是计算均值和方差的“轴” (axis)
    
    # 1. 计算均值 (Mean)
    #    BN: axis=0 (跨 N)
    #    LN: axis=1 (跨 D)
    sample_mean = np.mean(x, axis=1, keepdims=True) # (N, 1)

    # 2. 计算方差 (Variance)
    #    BN: axis=0 (跨 N)
    #    LN: axis=1 (跨 D)
    sample_var = np.var(x, axis=1, keepdims=True) # (N, 1)

    # 3. 标准化 (Normalize)
    #    x (N, D), sample_mean (N, 1), sample_var (N, 1)
    #    Numpy 的广播机制 (broadcasting) 会自动处理
    x_hat = (x - sample_mean) / np.sqrt(sample_var + eps)
    
    # 4. 缩放 (Scale) 和 位移 (Shift)
    #    gamma (D,), beta (D,)
    out = gamma * x_hat + beta
    
    # 5. 存储缓存 (Cache)
    #    LN 在 训练 和 测试 时行为一致，不需要 'running_mean'
    cache = (x, gamma, beta, eps, sample_mean, sample_var, x_hat)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return out, cache


def layernorm_backward(dout, cache):
    """Backward pass for layer normalization.

    For this implementation, you can heavily rely on the work you've done already
    for batch normalization.

    Inputs:
    - dout: Upstream derivatives, of shape (N, D)
    - cache: Variable of intermediates from layernorm_forward.

    Returns a tuple of:
    - dx: Gradient with respect to inputs x, of shape (N, D)
    - dgamma: Gradient with respect to scale parameter gamma, of shape (D,)
    - dbeta: Gradient with respect to shift parameter beta, of shape (D,)
    """
    dx, dgamma, dbeta = None, None, None
    ###########################################################################
    # TODO: Implement the backward pass for layer norm.                       #
    #                                                                         #
    # HINT: this can be done by slightly modifying your training-time         #
    # implementation of batch normalization. The hints to the forward pass    #
    # still apply!                                                            #
    ###########################################################################
    # 1. 解包
    (x, gamma, beta, eps, mu, var, x_hat) = cache
    N, D = dout.shape

    # 2. dgamma 和 dbeta (与 BN 完全相同)
    dgamma = np.sum(dout * x_hat, axis=0)
    dbeta = np.sum(dout, axis=0)

    # 3. dx_hat (与 BN 完全相同)
    dx_hat = dout * gamma # (N, D)

    # --- 以下是 LN 与 BN 的核心区别 ---
    # BN 的均值(mu)和方差(var)是 (D,)
    # LN 的均值(mu)和方差(var)是 (N, 1)
    
    # 4. 计算 dx
    # 这部分是 BN (alt) 公式的 "转置" 版本
    # (推导非常复杂, 但与 BN 的逻辑一致，只是轴不同)
    
    std = np.sqrt(var + eps)        # (N, 1)
    inv_std = 1.0 / std             # (N, 1)
    x_mu = x - mu                   # (N, D)
    
    # 4a. (dL/dvar)
    dvar = np.sum(dx_hat * x_mu * (-0.5) * (inv_std**3), axis=1, keepdims=True) # (N, 1)
    
    # 4b. (dL/dmu)
    dmu = np.sum(dx_hat * (-inv_std), axis=1, keepdims=True) - dvar * (2.0/D) * np.sum(x_mu, axis=1, keepdims=True) # (N, 1)
    
    # 4c. (dL/dx)
    dx = (dx_hat * inv_std) + (dvar * (2.0/D) * x_mu) + (dmu * (1.0/D))
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx, dgamma, dbeta


def dropout_forward(x, dropout_param):
    """Forward pass for inverted dropout.

    Note that this is different from the vanilla version of dropout.
    Here, p is the probability of keeping a neuron output, as opposed to
    the probability of dropping a neuron output.
    See http://cs231n.github.io/neural-networks-2/#reg for more details.

    Inputs:
    - x: Input data, of any shape
    - dropout_param: A dictionary with the following keys:
      - p: Dropout parameter. We keep each neuron output with probability p.
      - mode: 'test' or 'train'. If the mode is train, then perform dropout;
        if the mode is test, then just return the input.
      - seed: Seed for the random number generator. Passing seed makes this
        function deterministic, which is needed for gradient checking but not
        in real networks.

    Outputs:
    - out: Array of the same shape as x.
    - cache: tuple (dropout_param, mask). In training mode, mask is the dropout
      mask that was used to multiply the input; in test mode, mask is None.
    """
    p, mode = dropout_param["p"], dropout_param["mode"]
    if "seed" in dropout_param:
        np.random.seed(dropout_param["seed"])

    mask = None
    out = None

    if mode == "train":
        #######################################################################
        # TODO: Implement training phase forward pass for inverted dropout.   #
        # Store the dropout mask in the mask variable.                        #
        #######################################################################
        # 1. 创建一个二元掩码 (mask):
        #    np.random.rand(*x.shape) 创建一个和 x 形状相同的、[0, 1) 之间的随机矩阵
        #    < p : 将其变为布尔矩阵 (True/False)
        #    (True = 1, False = 0)
        mask = (np.random.rand(*x.shape) < p)
        
        # 2. 应用掩码 (丢弃)
        out = x * mask
        
        # 3. Inverted Dropout (反向缩放):
        #    为了在“测试”时保持输出的期望值不变，
        #    我们在“训练”时将所有“幸存”的神经元的值... 扩大 1/p 倍。
        out /= p
        #######################################################################
        #                           END OF YOUR CODE                          #
        #######################################################################
    elif mode == "test":
        #######################################################################
        # TODO: Implement the test phase forward pass for inverted dropout.   #
        #######################################################################
        out = x
        #######################################################################
        #                            END OF YOUR CODE                         #
        #######################################################################

    cache = (dropout_param, mask)
    out = out.astype(x.dtype, copy=False)

    return out, cache


def dropout_backward(dout, cache):
    """Backward pass for inverted dropout.

    Inputs:
    - dout: Upstream derivatives, of any shape
    - cache: (dropout_param, mask) from dropout_forward.
    """
    dropout_param, mask = cache
    mode = dropout_param["mode"]

    dx = None
    if mode == "train":
        #######################################################################
        # TODO: Implement training phase backward pass for inverted dropout   #
        #######################################################################
         # (关键修复)
        # 从字典中提取出 dropout 概率 p
        p = dropout_param["p"]
        
        # 1. 从缓存中获取掩码
        # 2. 将上游梯度 dout 应用于掩码
        #    在前向传播中被“杀死”(mask=0) 的神经元，
        #    其梯度 dx 也必须为 0。
        dx = dout * mask
        
        # 3. 应用反向缩放
        #    因为前向传播时 'out' 被 1/p 缩放了，
        #    所以反向传播时梯度也要被 1/p 缩放。
        dx /= p
        #######################################################################
        #                          END OF YOUR CODE                           #
        #######################################################################
    elif mode == "test":
        dx = dout
    return dx


def conv_forward_naive(x, w, b, conv_param):
    """A naive implementation of the forward pass for a convolutional layer.

    The input consists of N data points, each with C channels, height H and
    width W. We convolve each input with F different filters, where each filter
    spans all C channels and has height HH and width WW.

    Input:
    - x: Input data of shape (N, C, H, W)
    - w: Filter weights of shape (F, C, HH, WW)
    - b: Biases, of shape (F,)
    - conv_param: A dictionary with the following keys:
      - 'stride': The number of pixels between adjacent receptive fields in the
        horizontal and vertical directions.
      - 'pad': The number of pixels that will be used to zero-pad the input.

    During padding, 'pad' zeros should be placed symmetrically (i.e equally on both sides)
    along the height and width axes of the input. Be careful not to modfiy the original
    input x directly.

    Returns a tuple of:
    - out: Output data, of shape (N, F, H', W') where H' and W' are given by
      H' = 1 + (H + 2 * pad - HH) / stride
      W' = 1 + (W + 2 * pad - WW) / stride
    - cache: (x, w, b, conv_param)
    """
    out = None
    ###########################################################################
    # TODO: Implement the convolutional forward pass.                         #
    # Hint: you can use the function np.pad for padding.                      #
    ###########################################################################
    # 1. 获取参数
    N, C, H, W = x.shape
    F, _, HH, WW = w.shape
    stride = conv_param.get('stride', 1)
    pad = conv_param.get('pad', 0)

    # 2. 计算输出尺寸
    H_out = 1 + (H + 2 * pad - HH) // stride
    W_out = 1 + (W + 2 * pad - WW) // stride

    # 3. 初始化输出和应用填充 (Padding)
    out = np.zeros((N, F, H_out, W_out))
    
    # 'constant_value=0' 是默认的，但这里显式写出
    # ((0,0), (0,0)) - N 和 C 维度不填充
    # ((pad, pad), (pad, pad)) - H 和 W 维度两边各填充 pad 个 0
    x_pad = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), 
                   mode='constant', constant_values=0)

    # 4. 执行朴素（Naive）的 4 层 for 循环
    # 遍历每个样本
    for n in range(N):
        # 遍历每个滤波器 (filter)
        for f in range(F):
            # 遍历输出的高度
            for i in range(H_out):
                # 遍历输出的宽度
                for j in range(W_out):
                    
                    # 4a. 计算当前“感受野”(receptive field) 在 x_pad 上的坐标
                    h_start = i * stride
                    h_end = h_start + HH
                    w_start = j * stride
                    w_end = w_start + WW
                    
                    # 4b. 提取 x_pad 上的数据块 (patch)
                    x_patch = x_pad[n, :, h_start:h_end, w_start:w_end]
                    
                    # 4c. 提取当前滤波器
                    filter_f = w[f, :, :, :]
                    
                    # 4d. 核心计算：点积 (x_patch * filter) + 偏置 (bias)
                    # np.sum() 会自动处理元素相乘 (element-wise multiplication) 和求和
                    out[n, f, i, j] = np.sum(x_patch * filter_f) + b[f]
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    cache = (x, w, b, conv_param)
    return out, cache


def conv_backward_naive(dout, cache):
    """A naive implementation of the backward pass for a convolutional layer.

    Inputs:
    - dout: Upstream derivatives.
    - cache: A tuple of (x, w, b, conv_param) as in conv_forward_naive

    Returns a tuple of:
    - dx: Gradient with respect to x
    - dw: Gradient with respect to w
    - db: Gradient with respect to b
    """
    dx, dw, db = None, None, None
    ###########################################################################
    # TODO: Implement the convolutional backward pass.                        #
    ###########################################################################
    # 1. 解包缓存 (Unpack cache) 和获取参数
    x, w, b, conv_param = cache
    N, C, H, W = x.shape
    F, _, HH, WW = w.shape
    stride = conv_param.get('stride', 1)
    pad = conv_param.get('pad', 0)

    # 2. 计算输出尺寸 (与前向传播相同)
    H_out = 1 + (H + 2 * pad - HH) // stride
    W_out = 1 + (W + 2 * pad - WW) // stride

    # 3. 初始化梯度
    dx = np.zeros_like(x)
    dw = np.zeros_like(w)
    db = np.zeros_like(b)

    # 4. 创建填充 (padding)
    x_pad = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), 
                   mode='constant', constant_values=0)
    # 我们需要 dx_pad 来累积梯度，最后再“裁剪”掉 padding
    dx_pad = np.zeros_like(x_pad)

    # 5. 执行朴素的 4 层 for 循环 (与前向传播相同)
    # 遍历每个样本
    for n in range(N):
        # 遍历每个滤波器 (filter)
        for f in range(F):
            # 遍历输出的高度
            for i in range(H_out):
                # 遍历输出的宽度
                for j in range(W_out):
                    
                    # 5a. 获取上游梯度
                    dout_val = dout[n, f, i, j]
                    
                    # 5b. 计算 db (对偏置的梯度)
                    # 前向: out = ... + b
                    # 反向: db += 1 * dout_val
                    db[f] += dout_val
                    
                    # 5c. 计算 dw (对权重的梯度)
                    # 前向: out = sum(x_patch * w) + ...
                    # 反向: dw += x_patch * dout_val
                    h_start = i * stride
                    h_end = h_start + HH
                    w_start = j * stride
                    w_end = w_start + WW
                    x_patch = x_pad[n, :, h_start:h_end, w_start:w_end]
                    
                    dw[f, :, :, :] += x_patch * dout_val
                    
                    # 5d. 计算 dx_pad (对输入的梯度)
                    # 前向: out = sum(x_patch * w) + ...
                    # 反向: dx_patch += w * dout_val
                    # (注意：梯度是累加的)
                    dx_pad[n, :, h_start:h_end, w_start:w_end] += w[f, :, :, :] * dout_val

    # 6. “裁剪” (un-pad) dx
    # 裁剪掉我们之前添加的 padding，只保留原始 x 区域的梯度
    dx = dx_pad[:, :, pad:-pad, pad:-pad] 
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx, dw, db


def max_pool_forward_naive(x, pool_param):
    """A naive implementation of the forward pass for a max-pooling layer.

    Inputs:
    - x: Input data, of shape (N, C, H, W)
    - pool_param: dictionary with the following keys:
      - 'pool_height': The height of each pooling region
      - 'pool_width': The width of each pooling region
      - 'stride': The distance between adjacent pooling regions

    No padding is necessary here, eg you can assume:
      - (H - pool_height) % stride == 0
      - (W - pool_width) % stride == 0

    Returns a tuple of:
    - out: Output data, of shape (N, C, H', W') where H' and W' are given by
      H' = 1 + (H - pool_height) / stride
      W' = 1 + (W - pool_width) / stride
    - cache: (x, pool_param)
    """
    out = None
    ###########################################################################
    # TODO: Implement the max-pooling forward pass                            #
    ###########################################################################
    # 1. 获取参数
    N, C, H, W = x.shape
    pool_height = pool_param.get('pool_height', 2)
    pool_width = pool_param.get('pool_width', 2)
    stride = pool_param.get('stride', 2)

    # 2. 计算输出尺寸
    H_out = 1 + (H - pool_height) // stride
    W_out = 1 + (W - pool_width) // stride

    # 3. 初始化输出
    out = np.zeros((N, C, H_out, W_out))

    # 4. 执行朴素的 4 层 for 循环
    # 遍历每个样本
    for n in range(N):
        # 遍历每个通道
        for c in range(C):
            # 遍历输出的高度
            for i in range(H_out):
                # 遍历输出的宽度
                for j in range(W_out):
                    
                    # 4a. 计算当前“池化窗口”(pooling window) 的坐标
                    h_start = i * stride
                    h_end = h_start + pool_height
                    w_start = j * stride
                    w_end = w_start + pool_width
                    
                    # 4b. 提取数据块 (patch)
                    x_patch = x[n, c, h_start:h_end, w_start:w_end]
                    
                    # 4c. 核心计算：取最大值
                    out[n, c, i, j] = np.max(x_patch) 
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    cache = (x, pool_param)
    return out, cache


def max_pool_backward_naive(dout, cache):
    """A naive implementation of the backward pass for a max-pooling layer.

    Inputs:
    - dout: Upstream derivatives
    - cache: A tuple of (x, pool_param) as in the forward pass.

    Returns:
    - dx: Gradient with respect to x
    """
    dx = None
    ###########################################################################
    # TODO: Implement the max-pooling backward pass                           #
    ###########################################################################
    # 1. 解包缓存 (Unpack cache) 和获取参数
    x, pool_param = cache
    N, C, H, W = x.shape
    pool_height = pool_param.get('pool_height', 2)
    pool_width = pool_param.get('pool_width', 2)
    stride = pool_param.get('stride', 2)

    # 2. 计算输出尺寸 (与前向传播相同)
    H_out = 1 + (H - pool_height) // stride
    W_out = 1 + (W - pool_width) // stride
    
    # 3. 初始化梯度
    dx = np.zeros_like(x)

    # 4. 执行朴素的 4 层 for 循环
    # 遍历每个样本
    for n in range(N):
        # 遍历每个通道
        for c in range(C):
            # 遍历输出的高度
            for i in range(H_out):
                # 遍历输出的宽度
                for j in range(W_out):
                    
                    # 4a. 获取上游梯度
                    dout_val = dout[n, c, i, j]
                    
                    # 4b. 计算当前“池化窗口”(pooling window) 的坐标
                    h_start = i * stride
                    h_end = h_start + pool_height
                    w_start = j * stride
                    w_end = w_start + pool_width
                    
                    # 4c. 提取前向传播时的数据块 (patch)
                    x_patch = x[n, c, h_start:h_end, w_start:w_end]
                    
                    # 4d. 找到最大值
                    max_val = np.max(x_patch)
                    
                    # 4e. 核心逻辑：将梯度只传给“最大值”所在的位置
                    # (注意：如果最大值有多个，此朴素实现会将梯度*累加*到所有这些位置)
                    dx_patch = dx[n, c, h_start:h_end, w_start:w_end]
                    dx_patch[x_patch == max_val] += dout_val
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx


def spatial_batchnorm_forward(x, gamma, beta, bn_param):
    """Computes the forward pass for spatial batch normalization.

    Inputs:
    - x: Input data of shape (N, C, H, W)
    - gamma: Scale parameter, of shape (C,)
    - beta: Shift parameter, of shape (C,)
    - bn_param: Dictionary with the following keys:
      - mode: 'train' or 'test'; required
      - eps: Constant for numeric stability
      - momentum: Constant for running mean / variance. momentum=0 means that
        old information is discarded completely at every time step, while
        momentum=1 means that new information is never incorporated. The
        default of momentum=0.9 should work well in most situations.
      - running_mean: Array of shape (D,) giving running mean of features
      - running_var Array of shape (D,) giving running variance of features

    Returns a tuple of:
    - out: Output data, of shape (N, C, H, W)
    - cache: Values needed for the backward pass
    """
    out, cache = None, None

    ###########################################################################
    # TODO: Implement the forward pass for spatial batch normalization.       #
    #                                                                         #
    # HINT: You can implement spatial batch normalization by calling the      #
    # vanilla version of batch normalization you implemented above.           #
    # Your implementation should be very short; ours is less than five lines. #
    ###########################################################################
    # 1. 获取形状
    N, C, H, W = x.shape
    
    # 2. Reshape x 从 (N, C, H, W) 变为 (N*H*W, C)
    #    (N, C, H, W) -> (N, H, W, C)
    x_transposed = x.transpose(0, 2, 3, 1)
    #    (N, H, W, C) -> (N*H*W, C)
    x_reshaped = x_transposed.reshape(-1, C)

    # 3. 调用您已有的香草 batchnorm 函数
    #    它将正确地在 (N*H*W) 维度上归一化 C 个通道
    out_reshaped, cache = batchnorm_forward(x_reshaped, gamma, beta, bn_param)

    # 4. Reshape out 从 (N*H*W, C) 还原回 (N, C, H, W)
    #    (N*H*W, C) -> (N, H, W, C)
    out_transposed = out_reshaped.reshape(N, H, W, C)
    #    (N, H, W, C) -> (N, C, H, W)
    out = out_transposed.transpose(0, 3, 1, 2)
    
    # 5. 存储“香草”缓存和原始形状，以备反向传播使用
    # (我们不能只返回 cache, 因为反向传播需要原始形状)
    cache = (cache, x.shape) 
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################

    return out, cache


def spatial_batchnorm_backward(dout, cache):
    """Computes the backward pass for spatial batch normalization.

    Inputs:
    - dout: Upstream derivatives, of shape (N, C, H, W)
    - cache: Values from the forward pass

    Returns a tuple of:
    - dx: Gradient with respect to inputs, of shape (N, C, H, W)
    - dgamma: Gradient with respect to scale parameter, of shape (C,)
    - dbeta: Gradient with respect to shift parameter, of shape (C,)
    """
    dx, dgamma, dbeta = None, None, None

    ###########################################################################
    # TODO: Implement the backward pass for spatial batch normalization.      #
    #                                                                         #
    # HINT: You can implement spatial batch normalization by calling the      #
    # vanilla version of batch normalization you implemented above.           #
    # Your implementation should be very short; ours is less than five lines. #
    ###########################################################################
    # 1. 解包缓存
    vanilla_cache, x_shape = cache
    N, C, H, W = x_shape

    # 2. Reshape dout 从 (N, C, H, W) 变为 (N*H*W, C)
    #    (N, C, H, W) -> (N, H, W, C)
    dout_transposed = dout.transpose(0, 2, 3, 1)
    #    (N, H, W, C) -> (N*H*W, C)
    dout_reshaped = dout_transposed.reshape(-1, C)

    # 3. 调用香草 batchnorm 反向传播
    dx_reshaped, dgamma, dbeta = batchnorm_backward(dout_reshaped, vanilla_cache)

    # 4. Reshape dx 从 (N*H*W, C) 还原回 (N, C, H, W)
    #    (N*H*W, C) -> (N, H, W, C)
    dx_transposed = dx_reshaped.reshape(N, H, W, C)
    #    (N, H, W, C) -> (N, C, H, W)
    dx = dx_transposed.transpose(0, 3, 1, 2) 
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################

    return dx, dgamma, dbeta


def spatial_groupnorm_forward(x, gamma, beta, G, gn_param):
    """Computes the forward pass for spatial group normalization.
    
    In contrast to layer normalization, group normalization splits each entry in the data into G
    contiguous pieces, which it then normalizes independently. Per-feature shifting and scaling
    are then applied to the data, in a manner identical to that of batch normalization and layer
    normalization.

    Inputs:
    - x: Input data of shape (N, C, H, W)
    - gamma: Scale parameter, of shape (1, C, 1, 1)
    - beta: Shift parameter, of shape (1, C, 1, 1)
    - G: Integer mumber of groups to split into, should be a divisor of C
    - gn_param: Dictionary with the following keys:
      - eps: Constant for numeric stability

    Returns a tuple of:
    - out: Output data, of shape (N, C, H, W)
    - cache: Values needed for the backward pass
    """
    out, cache = None, None
    eps = gn_param.get("eps", 1e-5)
    ###########################################################################
    # TODO: Implement the forward pass for spatial group normalization.       #
    # This will be extremely similar to the layer norm implementation.        #
    # In particular, think about how you could transform the matrix so that   #
    # the bulk of the code is similar to both train-time batch normalization  #
    # and layer normalization!                                                #
    ###########################################################################
    # 1. 获取形状
    N, C, H, W = x.shape
    eps = gn_param.get("eps", 1e-5)
    
    # 2. 重塑 (Reshape)
    #    将 x (N, C, H, W) 变为 (N, G, C//G, H, W)
    #    然后合并 (C//G, H, W) 维度，使其类似于 LayerNorm 的 (N, D)
    x_reshaped = x.reshape(N, G, -1) # (N, G, C//G * H * W)
    
    # 3. 计算均值和方差 (类似于 LayerNorm，但在 G 个组上分别计算)
    #    我们沿着最后一个维度 (D_group = C//G * H * W) 计算
    mu = np.mean(x_reshaped, axis=2, keepdims=True) # (N, G, 1)
    var = np.var(x_reshaped, axis=2, keepdims=True) # (N, G, 1)

    # 4. 归一化
    #    (N, G, D_group)
    x_hat_reshaped = (x_reshaped - mu) / np.sqrt(var + eps)
    
    # 5. 还原形状
    x_hat = x_hat_reshaped.reshape(N, C, H, W)
    
    # 6. 缩放和位移
    #    gamma 和 beta 都是 (1, C, 1, 1)，利用广播
    out = gamma * x_hat + beta
    
    # 7. 存储缓存
    cache = (x, G, eps, mu, var, x_hat_reshaped, x_reshaped.shape, gamma) 
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return out, cache


def spatial_groupnorm_backward(dout, cache):
    """Computes the backward pass for spatial group normalization.

    Inputs:
    - dout: Upstream derivatives, of shape (N, C, H, W)
    - cache: Values from the forward pass

    Returns a tuple of:
    - dx: Gradient with respect to inputs, of shape (N, C, H, W)
    - dgamma: Gradient with respect to scale parameter, of shape (1, C, 1, 1)
    - dbeta: Gradient with respect to shift parameter, of shape (1, C, 1, 1)
    """
    dx, dgamma, dbeta = None, None, None

    ###########################################################################
    # TODO: Implement the backward pass for spatial group normalization.      #
    # This will be extremely similar to the layer norm implementation.        #
    ###########################################################################
    # 1. 解包缓存
    (x, G, eps, mu, var, x_hat_reshaped, x_reshaped_shape, gamma) = cache
    N, C, H, W = dout.shape
    D_group = x_reshaped_shape[2] # D_group = C//G * H * W

    # 2. dgamma, dbeta (与 BN/LN 类似)
    #    x_hat (N, C, H, W)
    x_hat = x_hat_reshped.reshape(N, C, H, W) 
    dgamma = np.sum(dout * x_hat, axis=(0, 2, 3), keepdims=True) # (1, C, 1, 1)
    dbeta = np.sum(dout, axis=(0, 2, 3), keepdims=True)       # (1, C, 1, 1)

    # 3. 重塑 (Reshape)
    dx_hat = dout * gamma                              # (N, C, H, W)
    dx_hat_reshaped = dx_hat.reshape(N, G, -1)           # (N, G, D_group)
    x_reshaped = x.reshape(N, G, -1)                   # (N, G, D_group)
    
    # 4. 计算 dx (类似于 LayerNorm 的反向传播, 但在 N*G 维度上)
    #    我们需要将 (N, G, D_group) 视为 (N*G, D_group) 来重用 LN 的逻辑
    #    (这步推导很复杂，但结果与 LN 相同，只是轴不同)
    
    dx_hat_reshaped_flat = dx_hat_reshaped.reshape(-1, D_group) # (N*G, D_group)
    x_reshaped_flat = x_reshaped.reshape(-1, D_group)           # (N*G, D_group)
    mu_flat = mu.reshape(-1, 1)                                 # (N*G, 1)
    var_flat = var.reshape(-1, 1)                               # (N*G, 1)
    
    std = np.sqrt(var_flat + eps)
    inv_std = 1.0 / std
    x_mu = x_reshaped_flat - mu_flat

    # 4a. (dL/dvar)
    dvar = np.sum(dx_hat_reshaped_flat * x_mu * (-0.5) * (inv_std**3), axis=1, keepdims=True) # (N*G, 1)
    
    # 4b. (dL/dmu)
    dmu = np.sum(dx_hat_reshaped_flat * (-inv_std), axis=1, keepdims=True) - dvar * (2.0/D_group) * np.sum(x_mu, axis=1, keepdims=True) # (N*G, 1)
    
    # 4c. (dL/dx)
    dx_reshaped_flat = (dx_hat_reshaped_flat * inv_std) + (dvar * (2.0/D_group) * x_mu) + (dmu * (1.0/D_group)) # (N*G, D_group)

    # 5. 还原形状
    dx = dx_reshaped_flat.reshape(N, C, H, W) 
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx, dgamma, dbeta
