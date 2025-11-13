
#架构层面

from builtins import range
from builtins import object
import os
import numpy as np

from ..layers import *
from ..layer_utils import *


class TwoLayerNet(object):
    """
    一个具有 ReLU 非线性和 softmax 损失的两层全连接神经网络，采用模块化层设计。
    我们假设输入维度为 D，隐藏层维度为 H，并对 C 个类别进行分类。
    该架构应为：仿射层 - ReLU激活 - 仿射层 - Softmax损失
    请注意，此类并未实现梯度下降；相反，它将与一个单独的 Solver 对象进行交互，该对象负责运行优化。
    模型的可学习参数存储在字典 self.params 中，该字典将参数名称映射到 NumPy 数组。
    """

    def __init__(
        self,
        input_dim=3 * 32 * 32,
        hidden_dim=100,
        num_classes=10,
        weight_scale=1e-3,
        reg=0.0,
    ):
        """
        初始化一个新的网络。
        输入：
        - input_dim：一个整数，表示输入的大小
        - hidden_dim：一个整数，表示隐藏层的大小
        - num_classes：一个整数，表示要分类的类别数量
        - weight_scale：标量，用于随机初始化权重的标准差
        - reg：标量，表示 L2 正则化强度
        """
        self.params = {}
        self.reg = reg

        ############################################################################
        # TODO: 初始化两层网络的权重和偏置。
        #权重应从以 0.0 为中心、标准差等于 weight_scale 的高斯分布中初始化，
        #而偏置应初始化为零。
        #所有权重和偏置都应存储在 self.params 字典中，
        #第一层的权重和偏置使用 'W1' 和 'b1' 键，
        #第二层的权重和偏置使用 'W2' 和 'b2' 键。
        ############################################################################

        # 1. 初始化第一层（输入层 -> 隐藏层）的参数
        # W1 的维度: (input_dim, hidden_dim)
        self.params['W1'] = np.random.normal(0.0, weight_scale, (input_dim, hidden_dim))
        #0.0:高斯分布均值,weight_scale高斯分布标准差,(input_dim, hidden_dim)数组的形状,
        #其中键是 'W1'，值是一个形状为 (input_dim, hidden_dim) 的 numpy 矩阵。
        # 这个矩阵里填满了“以 0.0 为中心、以 weight_scale 为标准差”的微小随机数。
        # b1 的维度: (hidden_dim,),偏置作用与隐藏层
        self.params['b1'] = np.zeros(hidden_dim)  #生成一个长度为 hidden_dim 的全零向量。
        
        # 2. 初始化第二层（隐藏层 -> 输出层）的参数
        # W2 的维度: (hidden_dim, num_classes)
        self.params['W2'] = np.random.normal(0.0, weight_scale, (hidden_dim, num_classes))
        # b2 的维度: (num_classes,),片制作用于输出类别
        self.params['b2'] = np.zeros(num_classes)
        ############################################################################
        #                             END OF YOUR CODE                             #
        ############################################################################

    def loss(self, X, y=None):
        """
        它根据模式（训练或测试）执行两个任务：
        前向传播 (Forward Pass): 计算输入 X 的得分。
        反向传播 (Backward Pass): 如果提供了标签 y，它会计算损失和所有参数的梯度。
        为一个 minibatch (小批量) 的数据计算损失和梯度。

        输入:
        - X: 输入数据数组，形状为 (N, d_1, ..., d_k)
        - y: 标签数组，形状为 (N,)。y[i] 给出 X[i] 的标签。
        
        返回:
        如果 y 为 None,则运行模型的“测试时”前向传播，并返回：
        - scores: 形状为 (N, C) 的数组，给出分类得分，其中 scores[i, c] 是 X[i] 对应类别 c 的得分。
        如果 y 不是 None,则运行“训练时”的前向和反向传播,并返回一个元组：
        - loss: 标量值，给出当前的损失
        - grads: 字典，键与 self.params 相同，将参数名映射到损失函数对这些参数的梯度。
        """
        scores = None
        ############################################################################
        # TODO: 前向传播:实现两层网络的前向传播，计算 X 的类别得分并将其存储在 scores 变量中。    #
        # class scores for X and storing them in the scores variable.              #
        ############################################################################
        # 从 self.params 字典中取出权重和偏置
        W1, b1 = self.params['W1'], self.params['b1']
        W2, b2 = self.params['W2'], self.params['b2']
        
        # 架构是: affine - relu - affine - softmax
        #
        # 第 1 层: Affine -> ReLU
        # 我们使用 "三明治" 层 affine_relu_forward
        # h1 是第一层的输出, cache1 存储了反向传播所需的信息
        h1, cache1 = affine_relu_forward(X, W1, b1)
        
        # 第 2 层: Affine
        # 这一层的输出就是最终的 "scores"
        # cache2 存储了反向传播所需的信息
        scores, cache2 = affine_forward(h1, W2, b2)
        ############################################################################
        #                             END OF YOUR CODE                             #
        ############################################################################

        # If y is None then we are in test mode so just return scores
        if y is None:
            return scores

        loss, grads = 0, {}
        ############################################################################
        # TODO: 反向传播：                                                          #
        #                                                                          #
        #实现两层网络的反向传播。
        # 将损失存储在 loss 变量中，将梯度存储在 grads 字典中。
        # 使用 softmax 计算数据损失，并确保 grads[k] 存有
        # self.params[k] 对应的梯度。别忘了添加 L2 正则化！
        # 注意: 为确保你的实现与我们的匹配并通过自动化测试，
        # 请确保你的 L2 正则化包含一个 0.5 的因子，以简化梯度表达式.                    
        ############################################################################
        # 1. 计算损失 (Loss)
        #    Loss = 数据损失 (Softmax Loss) + 正则化损失 (L2 Regularization)
        
        # 1a. 计算数据损失，并得到 Softmax 层的梯度 (dscores)
        data_loss, dscores = softmax_loss(scores, y)
        
        # 1b. 计算正则化损失
        #    L2 正则化 = 0.5 * reg * (W1^2 + W2^2)
        reg = self.reg
        reg_loss = 0.5 * reg * (np.sum(W1 * W1) + np.sum(W2 * W2))
        
        # 1c. 总损失 Total Loss = Data Loss (来自Softmax) + Regularization Loss (我们添加的惩罚)
        loss = data_loss + reg_loss
        
        
        # 2. 计算梯度 (Gradients) - 反向传播
        #    我们从 dscores (来自 softmax_loss) 开始反向传播
        
        # 2a. 反向传播到第 2 层 (Affine)
        #    输入: dscores, cache2
        #    输出: dh1 (给上一层的梯度), dW2, db2
        dh1, dW2, db2 = affine_backward(dscores, cache2)
        
        # 2b. 反向传播到第 1 层 (Affine - ReLU)
        #    输入: dh1, cache1
        #    输出: dx (我们不需要), dW1, db1
        dx, dW1, db1 = affine_relu_backward(dh1, cache1)
        
        
        # 3. 添加正则化项的梯度
        #    L2 梯度的导数是 reg * W
        dW1 += reg * W1
        dW2 += reg * W2
        
        # 4. 将所有梯度存入 grads 字典
        grads['W1'] = dW1
        grads['b1'] = db1
        grads['W2'] = dW2
        grads['b2'] = db2
        ############################################################################
        #                             END OF YOUR CODE                             #
        ############################################################################

        return loss, grads

    def save(self, fname):
      """Save model parameters."""
      fpath = os.path.join(os.path.dirname(__file__), "../saved/", fname)
      params = self.params
      np.save(fpath, params)
      print(fname, "saved.")
    
    def load(self, fname):
      """Load model parameters."""
      fpath = os.path.join(os.path.dirname(__file__), "../saved/", fname)
      if not os.path.exists(fpath):
        print(fname, "not available.")
        return False
      else:
        params = np.load(fpath, allow_pickle=True).item()
        self.params = params
        print(fname, "loaded.")
        return True



class FullyConnectedNet(object):
    """FullyConnectedNet 可以有任意多层，并且还增加了 Dropout 和 Batch/Layer Normalization 等高级功能
    一个用于多层全连接神经网络的类。
    网络包含任意数量的隐藏层、ReLU非线性激活和Softmax损失函数。
    它还将实现 Dropout 和 Batch/Layer Normalization (批量/层标准化) 作为选项。
    对于一个L层的网络，其架构将是：
    {仿射层 - [批量/层标准化] - ReLU激活 - [Dropout]} x (L - 1) - 仿射层 - Softmax
    其中，批量/层标准化和Dropout是可选的，并且 {...} 块重复 L - 1 次。
    可学习的参数存储在 self.params 字典中，并将使用 Solver 类进行学习。
    """

    def __init__(
        self,
        hidden_dims,
        input_dim=3 * 32 * 32,
        num_classes=10,
        dropout_keep_ratio=1,
        normalization=None,
        reg=0.0,
        weight_scale=1e-2,
        dtype=np.float32,
        seed=None,
    ):
        """Initialize a new FullyConnectedNet.

        输入:
    - hidden_dims: 一个整数列表，给出每个隐藏层的大小。
    - input_dim: 整数，给出输入的大小。
    - num_classes: 整数，给出要分类的类别数。
    - dropout_keep_ratio: 0到1之间的标量，给出 dropout 强度。
        如果 dropout_keep_ratio=1，则网络根本不使用 dropout。
    - normalization: 网络应使用哪种类型的标准化。
        有效值为 "batchnorm", "layernorm", 或 None (默认无标准化)。
    - reg: 标量，给出 L2 正则化强度。
    - weight_scale: 标量，给出用于权重随机初始化的高斯分布的标准差。
    - dtype: numpy 数据类型对象；所有计算将使用此数据类型执行。
        float32 更快但精度较低，因此在进行数值梯度检查时应使用 float64。
    - seed: 如果不是 None，则将此随机种子传递给 dropout 层。
        这将使 dropout 层具有确定性，以便我们可以对模型进行梯度检查。
        """
        self.normalization = normalization
        self.use_dropout = dropout_keep_ratio != 1
        self.reg = reg
        self.num_layers = 1 + len(hidden_dims)
        self.dtype = dtype
        self.params = {}

        ############################################################################
        # TODO: 初始化网络的参数，将所有值存储在 self.params 字典中。
        # 将第一层的权重和偏置存储在 W1 和 b1 中；第二层使用 W2 和 b2，依此类推。
        # 权重应从以 0 为中心、标准差等于 weight_scale 的正态分布中初始化。偏置应初始化为零。
        # 当使用批量标准化时，将第一层的缩放(scale)和位移(shift)参数
        # 存储在 gamma1 和 beta1 中；第二层使用 gamma2 和 beta2，依此类推。
        # 缩放参数应初始化为 1，位移参数应初始化为 0。                          #
        ############################################################################
        # 1. 创建一个包含所有层维度的列表，方便循环
        # 例如: if hidden_dims=[100, 50], 则 dims = [input_dim, 100, 50, num_classes]
        dims = [input_dim] + hidden_dims + [num_classes]
        
        # 2. 循环遍历所有层 (从第 1 层到第 self.num_layers 层)
        # self.num_layers 是总层数 (len(hidden_dims) + 1)
        # range(self.num_layers) 会生成 0, 1, ..., (num_layers-1)
        for i in range(self.num_layers):
            # 我们的参数命名是从 'W1', 'b1' 开始的，所以索引是 i+1
            layer_index_str = str(i + 1)
            
            # 获取当前层的输入维度和输出维度
            # 第 1 层(i=0): in_dim = dims[0], out_dim = dims[1]
            # 第 2 层(i=1): in_dim = dims[1], out_dim = dims[2]
            # ...
            in_dim = dims[i]
            out_dim = dims[i + 1]
            
            # 2a. 初始化权重 (W) 和偏置 (b)
            # W 的形状: (in_dim, out_dim)
            # b 的形状: (out_dim,)
            self.params['W' + layer_index_str] = np.random.normal(0.0, weight_scale, (in_dim, out_dim))
            self.params['b' + layer_index_str] = np.zeros(out_dim)
            
            # 2b. 如果使用了标准化 (batchnorm 或 layernorm)
            # 注意: 标准化只应用于隐藏层 (1 到 L-1), 最后一层 (L) 不应用
            if self.normalization is not None and (i < self.num_layers - 1):
                # gamma (缩放) 初始化为 1
                # beta (位移) 初始化为 0
                # 它们的形状都是 (out_dim,)，因为它们作用于仿射层的输出
                self.params['gamma' + layer_index_str] = np.ones(out_dim)
                self.params['beta' + layer_index_str] = np.zeros(out_dim)
        ############################################################################
        #                             END OF YOUR CODE                             #
        ############################################################################

        # 使用丢弃法时，我们需要向每个丢弃层传递一个 dropout_param 字典，
        # 以便该层知晓丢弃概率和模式（训练/测试）。您可以向每个丢弃层传递相同的 dropout_param。.
        self.dropout_param = {}
        if self.use_dropout:
            self.dropout_param = {"mode": "train", "p": dropout_keep_ratio}
            if seed is not None:
                self.dropout_param["seed"] = seed

        # 使用批量归一化时，我们需要跟踪运行均值和方差，因此需要向每个批量归一化层传递一个特殊的 bn_param 对象。
        # 您应该将 self.bn_params[0] 传递给第一个批量归一化层的前向传播，
        # 将 self.bn_params[1] 传递给第二个批量归一化层的前向传播，依此类推。
        self.bn_params = []
        if self.normalization == "batchnorm":
            self.bn_params = [{"mode": "train"} for i in range(self.num_layers - 1)]
        if self.normalization == "layernorm":
            self.bn_params = [{} for i in range(self.num_layers - 1)]

        # Cast all parameters to the correct datatype.
        for k, v in self.params.items():
            self.params[k] = v.astype(dtype)

    def loss(self, X, y=None):
        """Compute loss and gradient for the fully connected net.
        
        为全连接网络计算损失和梯度。

        输入:
        - X: 输入数据数组，形状为 (N, d_1, ..., d_k)
        - y: 标签数组，形状为 (N,)。y[i] 给出 X[i] 的标签。

        返回:
        如果 y 为 None，则运行模型的“测试时”前向传播，并返回：
        - scores: 形状为 (N, C) 的数组，给出分类得分，
        其中 scores[i, c] 是 X[i] 对应类别 c 的得分。

        如果 y 不是 None，则运行“训练时”的前向和反向传播，并返回一个元组：
        - loss: 标量值，给出当前的损失
        - grads: 字典，键与 self.params 相同，将参数名映射到
        损失函数对这些参数的梯度。
        """
        X = X.astype(self.dtype)
        mode = "test" if y is None else "train"

        # Set train/test mode for batchnorm params and dropout param since they
        # behave differently during training and testing.
        if self.use_dropout:
            self.dropout_param["mode"] = mode
        if self.normalization == "batchnorm":
            for bn_param in self.bn_params:
                bn_param["mode"] = mode
        scores = None
        ############################################################################
        # TODO: 实现全连接网络的前向传播，
        # 计算 X 的类别得分并将其存储在 scores 变量中。
        # 当使用 dropout 时，你需要将 self.dropout_param 传递给
        # 每个 dropout 的前向传播。
        # 当使用批量标准化时，你需要将 self.bn_params[0] 传递给
        # 第一个批量标准化层的前向传播，将 self.bn_params[1] 传递给
        # 第二个批量标准化层的前向传播，依此类推。                                                           #
        ############################################################################
        # 我们需要一个地方来存储每一层的 "cache" (缓存)
        # cache 用于在反向传播时传递信息
        caches = {}
        
        # L 层的架构是:
        # {affine - [norm] - relu - [dropout]} x (L - 1) - affine - softmax
        
        current_input = X
        reg_loss_total = 0.0 # 我们可以在前向传播时顺便计算正则化损失

        # 循环处理第 1 层到第 L-1 层 (带 norm, relu, dropout 的隐藏层)
        for i in range(1, self.num_layers):
            layer_index_str = str(i)
            W = self.params['W' + layer_index_str]
            b = self.params['b' + layer_index_str]
            
            # 1. Affine
            affine_out, cache_aff = affine_forward(current_input, W, b)
            
            # 2. [Normalization] (Batchnorm / Layernorm)
            norm_out = affine_out
            cache_norm = None
            if self.normalization == 'batchnorm':
                gamma = self.params['gamma' + layer_index_str]
                beta = self.params['beta' + layer_index_str]
                norm_out, cache_norm = batchnorm_forward(affine_out, gamma, beta, self.bn_params[i - 1])
            elif self.normalization == 'layernorm':
                gamma = self.params['gamma' + layer_index_str]
                beta = self.params['beta' + layer_index_str]
                norm_out, cache_norm = layernorm_forward(affine_out, gamma, beta, self.bn_params[i - 1])
            
            # 3. ReLU
            relu_out, cache_relu = relu_forward(norm_out)
            
            # 4. [Dropout]
            drop_out = relu_out
            cache_drop = None
            if self.use_dropout:
                drop_out, cache_drop = dropout_forward(relu_out, self.dropout_param)
            
            # 5. 存储所有缓存，并为下一层准备输入
            caches[i] = (cache_aff, cache_norm, cache_relu, cache_drop)
            current_input = drop_out
            
            # 6. 累加这一层的正则化损失
            reg_loss_total += np.sum(W * W)

        # ---------------------------------------------------------------------
        # 单独处理第 L 层 (最后一层，只有 Affine)
        L = self.num_layers
        WL = self.params['W' + str(L)]
        bL = self.params['b' + str(L)]
        
        scores, cache_L = affine_forward(current_input, WL, bL)
        caches[L] = (cache_L, None, None, None) # 保持元组结构一致
        
        # 累加最后一层的正则化损失
        reg_loss_total += np.sum(WL * WL)
        ############################################################################
        #                             END OF YOUR CODE                             #
        ############################################################################

        # If test mode return early.
        if mode == "test":
            return scores

        loss, grads = 0.0, {}
        ############################################################################
        # TODO: 现全连接网络的反向传播。
       # 将损失存储在 loss 变量中，将梯度存储在 grads 字典中。
       # 使用 softmax 计算数据损失，并确保 grads[k] 存有
       # self.params[k] 对应的梯度。别忘了添加 L2 正则化！
       # 当使用批量/层标准化时，你不需要对
       # 缩放(scale)和位移(shift)参数（gamma 和 beta）进行正则化。
       # 注意: 为确保你的实现与我们的匹配并通过自动化测试，
       # 请确保你的 L2 正则化包含一个 0.5 的因子，以简化梯度表达式。                #
        ############################################################################
        # 1. 计算总损失 (Data Loss + Regularization Loss)
        data_loss, dscores = softmax_loss(scores, y)
        reg_loss = 0.5 * self.reg * reg_loss_total # 别忘了乘以 0.5 和 self.reg
        loss = data_loss + reg_loss
        
        
        # 2. 反向传播
        
        # ---------------------------------------------------------------------
        # 2a. 单独处理第 L 层 (最后一层，只有 Affine)
        upstream_grad = dscores # 反向传播的起点
        
        (cache_aff_L, _, _, _) = caches[L] # 提取缓存
        upstream_grad, dWL, dbL = affine_backward(upstream_grad, cache_aff_L)
        
        # 存储梯度 (别忘了加上正则化梯度)
        grads['W' + str(L)] = dWL + self.reg * WL
        grads['b' + str(L)] = dbL
        
        # ---------------------------------------------------------------------
        # 2b. 循环处理第 L-1 层 到 第 1 层 (倒着来)
        # range(start, stop, step)
        # L=3, L-1=2, range(2, 0, -1) -> i 会等于 2, 1
        for i in range(self.num_layers - 1, 0, -1):
            # 提取这一层的缓存
            (cache_aff, cache_norm, cache_relu, cache_drop) = caches[i]
            
            # 1. [Dropout] backward (倒序)
            if self.use_dropout:
                upstream_grad = dropout_backward(upstream_grad, cache_drop)
            
            # 2. ReLU backward
            upstream_grad = relu_backward(upstream_grad, cache_relu)
            
            # 3. [Normalization] backward
            if self.normalization == 'batchnorm':
                upstream_grad, dgamma, dbeta = batchnorm_backward(upstream_grad, cache_norm)
                grads['gamma' + str(i)] = dgamma
                grads['beta' + str(i)] = dbeta
            elif self.normalization == 'layernorm':
                upstream_grad, dgamma, dbeta = layernorm_backward(upstream_grad, cache_norm)
                grads['gamma' + str(i)] = dgamma
                grads['beta' + str(i)] = dbeta

            # 4. Affine backward
            upstream_grad, dW, db = affine_backward(upstream_grad, cache_aff)
            
            # 5. 存储梯度 (加上正则化梯度)
            grads['W' + str(i)] = dW + self.reg * self.params['W' + str(i)]
            grads['b' + str(i)] = db
        ############################################################################
        #                             END OF YOUR CODE                             #
        ############################################################################

        return loss, grads


    def save(self, fname):
      """Save model parameters."""
      fpath = os.path.join(os.path.dirname(__file__), "../saved/", fname)
      params = self.params
      np.save(fpath, params)
      print(fname, "saved.")
    
    def load(self, fname):
      """Load model parameters."""
      fpath = os.path.join(os.path.dirname(__file__), "../saved/", fname)
      if not os.path.exists(fpath):
        print(fname, "not available.")
        return False
      else:
        params = np.load(fpath, allow_pickle=True).item()
        self.params = params
        print(fname, "loaded.")
        return True