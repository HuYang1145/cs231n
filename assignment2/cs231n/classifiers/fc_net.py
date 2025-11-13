from builtins import range
from builtins import object
import numpy as np

from ..layers import *
from ..layer_utils import *


class FullyConnectedNet(object):
    """Class for a multi-layer fully connected neural network.

    Network contains an arbitrary number of hidden layers, ReLU nonlinearities,
    and a softmax loss function. This will also implement dropout and batch/layer
    normalization as options. For a network with L layers, the architecture will be

    {affine - [batch/layer norm] - relu - [dropout]} x (L - 1) - affine - softmax

    where batch/layer normalization and dropout are optional and the {...} block is
    repeated L - 1 times.

    Learnable parameters are stored in the self.params dictionary and will be learned
    using the Solver class.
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

        Inputs:
        - hidden_dims: A list of integers giving the size of each hidden layer.
        - input_dim: An integer giving the size of the input.
        - num_classes: An integer giving the number of classes to classify.
        - dropout_keep_ratio: Scalar between 0 and 1 giving dropout strength.
            If dropout_keep_ratio=1 then the network should not use dropout at all.
        - normalization: What type of normalization the network should use. Valid values
            are "batchnorm", "layernorm", or None for no normalization (the default).
        - reg: Scalar giving L2 regularization strength.
        - weight_scale: Scalar giving the standard deviation for random
            initialization of the weights.
        - dtype: A numpy datatype object; all computations will be performed using
            this datatype. float32 is faster but less accurate, so you should use
            float64 for numeric gradient checking.
        - seed: If not None, then pass this random seed to the dropout layers.
            This will make the dropout layers deteriminstic so we can gradient check the model.
        """
        self.normalization = normalization
        self.use_dropout = dropout_keep_ratio != 1
        self.reg = reg
        self.num_layers = 1 + len(hidden_dims)
        self.dtype = dtype
        self.params = {}

        ############################################################################
        # TODO: Initialize the parameters of the network, storing all values in    #
        # the self.params dictionary. Store weights and biases for the first layer #
        # in W1 and b1; for the second layer use W2 and b2, etc. Weights should be #
        # initialized from a normal distribution centered at 0 with standard       #
        # deviation equal to weight_scale. Biases should be initialized to zero.   #
        #                                                                          #
        # When using batch normalization, store scale and shift parameters for the #
        # first layer in gamma1 and beta1; for the second layer use gamma2 and     #
        # beta2, etc. Scale parameters should be initialized to ones and shift     #
        # parameters should be initialized to zeros.                               #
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

        # When using dropout we need to pass a dropout_param dictionary to each
        # dropout layer so that the layer knows the dropout probability and the mode
        # (train / test). You can pass the same dropout_param to each dropout layer.
        self.dropout_param = {}
        if self.use_dropout:
            self.dropout_param = {"mode": "train", "p": dropout_keep_ratio}
            if seed is not None:
                self.dropout_param["seed"] = seed

        # With batch normalization we need to keep track of running means and
        # variances, so we need to pass a special bn_param object to each batch
        # normalization layer. You should pass self.bn_params[0] to the forward pass
        # of the first batch normalization layer, self.bn_params[1] to the forward
        # pass of the second batch normalization layer, etc.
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
        
        Inputs:
        - X: Array of input data of shape (N, d_1, ..., d_k)
        - y: Array of labels, of shape (N,). y[i] gives the label for X[i].

        Returns:
        If y is None, then run a test-time forward pass of the model and return:
        - scores: Array of shape (N, C) giving classification scores, where
            scores[i, c] is the classification score for X[i] and class c.

        If y is not None, then run a training-time forward and backward pass and
        return a tuple of:
        - loss: Scalar value giving the loss
        - grads: Dictionary with the same keys as self.params, mapping parameter
            names to gradients of the loss with respect to those parameters.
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
        # TODO: Implement the forward pass for the fully connected net, computing  #
        # the class scores for X and storing them in the scores variable.          #
        #                                                                          #
        # When using dropout, you'll need to pass self.dropout_param to each       #
        # dropout forward pass.                                                    #
        #                                                                          #
        # When using batch normalization, you'll need to pass self.bn_params[0] to #
        # the forward pass for the first batch normalization layer, pass           #
        # self.bn_params[1] to the forward pass for the second batch normalization #
        # layer, etc.                                                              #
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
        # TODO: Implement the backward pass for the fully connected net. Store the #
        # loss in the loss variable and gradients in the grads dictionary. Compute #
        # data loss using softmax, and make sure that grads[k] holds the gradients #
        # for self.params[k]. Don't forget to add L2 regularization!               #
        #                                                                          #
        # When using batch/layer normalization, you don't need to regularize the   #
        # scale and shift parameters.                                              #
        #                                                                          #
        # NOTE: To ensure that your implementation matches ours and you pass the   #
        # automated tests, make sure that your L2 regularization includes a factor #
        # of 0.5 to simplify the expression for the gradient.                      #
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
