from builtins import range
import numpy as np

#一个现代、稳定且防过拟合的“块” (Block) 是：
#{ 仿射层 (Affine) } -> { 稳定器 (BatchNorm) } -> { 激活层 (ReLU) } -> { 正则化 (Dropout) }


def affine_forward(x, w, b):
  #全连接层（Fully-Connected Layer）的前向传播。
  #它的核心数学公式是 h = X dot W + b。
  #它会先把多维的输入 x 展平（reshape）成一个 (N, D) 的 2D 矩阵，然后再进行计算。
    """
    输入：
    x: 原始数据 X       / 上一层的输出
    w: 第1层权重 W1     /这一层的权重
    b: 第1层偏置 b1     /这一层的偏置
    输出：
    out，这是relu的输入
    cache: 内部存着 (X, W1, b1)
    """
    out = None
    ###########################################################################
    # TODO: Implement the affine forward pass. Store the result in out. You   #
    # will need to reshape the input into rows.                               #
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
  #这是全连接层的反向传播。它接收上游传来的梯度 dout，然后根据缓存 cache（在前向传播中保存的 x, w, b）
  # 计算并返回三个梯度：dx（对输入的梯度）、dw（对权重的梯度）和 db（对偏置的梯度）
    """
    输入：
    dout：softmax的dx，dscoes
    cache：这一层的w与b，以及上一层的输出h
    输出：cache的三个梯度：dw2,db2,dh1，用于传递给上一层
    """
    x, w, b = cache
    dx, dw, db = None, None, None
    ###########################################################################
    # TODO: Implement the affine backward pass.                               #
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
  #这是 ReLU (Rectified Linear Unit) 激活函数的前向传播。它的数学公式是 out = \max(0, x)。
  #一个单层的 affine_forward 本身就是一个完整的线性分类器！
  #TwoLayerNet 的本质就是把两个线性分类器“堆叠”在一起（中间夹一个 ReLU 来增加非线性
    """
    输入：x，就是上一层affine_forward 的输出 out
    输出：out: 我们给它起名叫 h1 (这是隐藏层的最终输出)
    cache: 我们叫它 内部存着上一层的out，就是自己的输入
    """
    out = None
    ###########################################################################
    # TODO: Implement the ReLU forward pass.                                  #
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
  #ReLU 激活函数的反向传播。它接收上游梯度 dout，并根据缓存 cache（即原始输入 x）来计算梯度 dx。
  # 规则是：在 x > 0 的地方，梯度dout“通过”；在 x <= 0 的地方，梯度被“截断”变为 0。
    """
    输入：
    dout: 前一层的输出 dx (dh1)（反向）
    cache: 前一层的out
    输出：
    dx: 这是传给上一层的“新”梯度
    """
    dx, x = None, cache
    ###########################################################################
    # TODO: Implement the ReLU backward pass.                                 #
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


def batchnorm_forward(x, gamma, beta, bn_param):
    
    # 第 10 层 (Layer 10) 的“输入”是第 9 层 (Layer 9) 的“输出”。在训练刚开始时，Layer 1 到 Layer 9 的权重 W 都在疯狂地改变。
    # 这导致 Layer 9 输出给 Layer 10 的数据分布（即数据的“均值”和“方差”）也在每时每刻都剧烈变化。
    # 对于 Layer 10 来说，它就像在试图瞄准一个疯狂移动的靶子。它刚要学会如何处理一种分布的数据，
    # 下一秒 Layer 9 就变了，它又得重新学。这导致训练非常缓慢和困难。
    # Batchnorm 的解决方案： Batchnorm 就像一个“数据安检员”，它站在 Layer 9 和 Layer 10 之间。
    # 它对数据（一个 mini-batch）说：“停下！”
    # 标准化：它不管你从上一层来的时候是什么分布，它强行计算当前这个小批量数据的均值 (mean) 和方差 (variance)。
    # 归一化：它用这个均值和方差，把数据强行“拉”回一个标准的、稳定的分布上（均值为 0，方差为 1）。
    # 缩放和位移：它还引入了两个可学习的参数 gamma 和 beta。它允许网络在“标准分布”的基础上，
    # 自己学习一个最舒服的、新的分布（out = gamma * x_hat + beta）。
    # 效果：Layer 10 (的 relu 部分) 再也不用面对“移动的靶子”了。它永远都会看到一个分布稳定的、干净的数据。
    # 这使得训练速度飙升，并且网络更不容易“爆炸”。
    
    # 输入 (batchnorm_forward)
    # x：输入数据。通常是上一层 affine_forward 的输出。（形状 (N, D)，N是批量大小, D是特征数）
    # gamma：可学习的“缩放”参数。网络自己会学。（形状 (D,)）
    # beta：可学习的“位移”参数。网络自己会学。（形状 (D,)）
    # bn_param：一个配置字典，告诉它现在是“训练”还是“测试”。
    # 输出 (batchnorm_forward)
    # out：标准化并“缩放/位移” 后的数据。它会作为下一层 relu_forward 的输入。（形状 (N, D)）
    # cache：一个包含所有中间计算值（如 sample_mean, sample_var, x_hat 等）的元组，反向传播时必须用到。
    
    # 区分了训练模式和测试模式
    # 训练模式 (Train Mode)我们拿到一个 mini-batch 的数据（比如 64 张图片）。
    # 我们计算这 64 张图片的均值 (sample_mean) 和方差 (sample_var)。我们用“当前批次”的统计数据来标准化“当前批次”。 
    # 但是测试模式时这个层完全不能启用，完全不计算“当前批次”的均值和方差。
    # 使用全局的 running_ 均值/方差来标准化，不更新任何东西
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
  #批量标准化的反向传播。这是这门课里数学上最复杂的部分之一，它需要根据计算图推导 dx, dgamma, dbeta。
    """
    批量归一化的反向传播。对于此实现，您应当在纸上写出批量归一化的计算图，并通过中间节点反向传播梯度。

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
  #batchnorm_backward 的一个替代版本，它使用了一个更简化的公式来计算梯度。
    """
    Alternative backward pass for batch normalization.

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
  #与 Batch Norm几乎一样，标准化 -> 缩放 -> 位移
  #它不是在“批次”维度上（N）标准化，而是在“特征”维度上（D）对每一个样本独立进行标准化。
    """
    比喻： 假设一个批次有 N=4 个学生，每个学生有 D=3 个特征（分数）。 x = [[10, 20, 30], 
    # 学生 A [12, 18, 33], # 学生 B [ 8, 22, 27], # 学生 C [14, 16, 36]] # 学生 D
    
  atchNorm 会做什么？
    计算特征 1 (10, 12, 8, 14) 的均值和方差。
    计算特征 2 (20, 18, 22, 16) 的均值和方差。
    计算特征 3 (30, 33, 27, 36) 的均值和方差。
    它需要 (N > 1) 才能工作。
    
  LayerNorm 会做什么？
  计算学生 A (10, 20, 30) 的均值和方差。
  计算学生 B (12, 18, 33) 的均值和方差。
  计算学生 C ( 8, 22, 27) 的均值和方差。
  计算学生 D (14, 16, 36) 的均值和方差。
  它不关心 N 是多少！N=1 也能完美运行。现代 RNN 的标准配置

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
  #层标准化的反向传播
    """
    Backward pass for layer normalization.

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
    dx = (dx_hat * inv_std) + (dvar * (2.0/D) * x_mu) + (dmu * (1.0/N))
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx, dgamma, dbeta


def dropout_forward(x, dropout_param):
  #正则化层，防止过拟合。
    """   
  训练模式 (mode = 'train')：
    以概率 p（比如 0.5）随机生成一个“掩码 (mask)”。
    将 x 乘以这个掩码（x * mask），一半的神经元被“清零”了。
    （关键！） 将所有“幸存”的神经元的值除以 p（out = (x * mask) / p）。
    为什么？ 为了保证在训练和测试时，层的期望输出值是一样的。
  
  测试模式 (mode = 'test')：
    什么都不做。out = x。
    因为我们在训练时已经用 1/p 缩放过了，所以测试时直接“全员上岗”就能得到正确的结果。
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
  # 这是 Dropout 层的反向传播。它只在训练（train）模式下工作，
  # 它会把上游梯度 dout 乘以 dropout_forward 时保存的 mask（掩码），
  # 只让那些在前向传播中被“保留”的神经元通过梯度。
    """
    Perform the backward pass for (inverted) dropout.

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
  #卷积层的前向传播的“朴素”（naive）实现。它使用大量的 for 循环来模拟卷积核（w）在输入图像（x）上“滑动”并计算点积的过程。
    """
    A naive implementation of the forward pass for a convolutional layer.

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

    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    cache = (x, w, b, conv_param)
    return out, cache


def conv_backward_naive(dout, cache):
  #卷积层的反向传播的“朴素”实现。
    """
    A naive implementation of the backward pass for a convolutional layer.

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

    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx, dw, db


def max_pool_forward_naive(x, pool_param):
  #最大池化（Max Pooling）的前向传播
  #它在输入 x 上滑动一个窗口，并只取窗口内的最大值，以此来实现“下采样”（缩小图像尺寸）。
    """
    A naive implementation of the forward pass for a max-pooling layer.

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

    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    cache = (x, pool_param)
    return out, cache


def max_pool_backward_naive(dout, cache):
  #最大池化的反向传播。它将上游梯度 dout 只传递给在前向传播中被选中的那个“最大值”所对应的位置，其他位置的梯度为 0。
    """
    A naive implementation of the backward pass for a max-pooling layer.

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

    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx


def spatial_batchnorm_forward(x, gamma, beta, bn_param):
  #这是用于**空间（Spatial）**数据的批量标准化，
  # 专门给卷积层（输入形状为 N, C, H, W）使用。它本质上是 batchnorm 的一个“包装器”（wrapper）。
    """
    Computes the forward pass for spatial batch normalization.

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

    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################

    return out, cache


def spatial_batchnorm_backward(dout, cache):
    """
    Computes the backward pass for spatial batch normalization.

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

    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################

    return dx, dgamma, dbeta


def spatial_groupnorm_forward(x, gamma, beta, G, gn_param):
  #组标准化 (Group Normalization)。这是另一种标准化技术，它把通道（C）分成 G 组，然后在组内进行标准化。
    """
    Computes the forward pass for spatial group normalization.
    In contrast to layer normalization, group normalization splits each entry
    in the data into G contiguous pieces, which it then normalizes independently.
    Per feature shifting and scaling are then applied to the data, in a manner identical to that of batch normalization and layer normalization.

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

    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return out, cache


def spatial_groupnorm_backward(dout, cache):
    """
    Computes the backward pass for spatial group normalization.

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

    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx, dgamma, dbeta


def svm_loss(x, y):
    """
    Computes the loss and gradient using for multiclass SVM classification.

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
    # TODO: Copy over your solution from A1.
    ###########################################################################
    # N 是批量大小
    N = x.shape[0]
    
    # 1. 计算正确类别的得分
    #    np.arange(N) 产生 [0, 1, ..., N-1]
    #    y              是 [y[0], y[1], ..., y[N-1]]
    #    这利用了 numpy 的高级索引，高效地取出每个样本的正确类别得分
    #    结果 shape (N,)
    correct_class_scores = x[np.arange(N), y]
    
    # 2. 计算 Margins (间隔)
    #    公式: margins = score_j - score_yi + delta (这里 delta=1)
    #    我们使用广播 (broadcasting):
    #    x (N, C) - correct_class_scores.reshape(N, 1) (N, 1) + 1
    margins = x - correct_class_scores.reshape(N, 1) + 1.0
    
    # 3. 将正确类别位置的 margin 设为 0
    #    因为损失只计算“错误类别”与“正确类别”的差距
    margins[np.arange(N), y] = 0
    
    # 4. Hinge Loss: L = max(0, margins)
    #    所有小于 0 的 margin 都被设为 0，因为它们已经满足了“安全边界”
    margins = np.maximum(0, margins)
    
    # 5. 计算数据损失 (Data Loss)
    #    将所有正的 margin 相加，然后除以 N (平均)
    loss = np.sum(margins) / N
    
    # --- 到此为止是 Loss, 下面是 Gradient (dx) ---
    
    # 6. 初始化梯度 dx
    #    我们从一个“掩码” (mask) 开始，它表示哪些 margin > 0
    #    (margins > 0) 会产生一个布尔矩阵，.astype(int) 将其转为 0 和 1
    dx_mask = (margins > 0).astype(int)
    
    # 7. 计算每个样本有多少个“违规”的类别
    #    axis=1 表示按行求和。
    #    row_sum[i] = 第 i 个样本中，有多少个 j (j != yi) 的 margin > 0
    row_sum = np.sum(dx_mask, axis=1) # shape (N,)
    
    # 8. 设置正确类别 yi 的梯度
    #    对于 yi，它的梯度是 -sum(所有 j != yi 且 margin > 0 的次数)
    dx_mask[np.arange(N), y] = -row_sum
    
    # 9. 计算平均梯度
    #    因为 loss 除以了 N，所以梯度也要除以 N
    dx = dx_mask / N
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return loss, dx


def softmax_loss(x, y):
    """
    Computes the loss and gradient for softmax classification.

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
    # TODO: Copy over your solution from A1.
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
