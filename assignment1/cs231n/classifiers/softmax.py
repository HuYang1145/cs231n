from builtins import range
import numpy as np
from random import shuffle
from past.builtins import xrange


def softmax_loss_naive(W, X, y, reg):
    """
    Softmax 损失函数，朴素实现（使用循环）
    输入的维度为 D，有 C 个类别，我们对 N 个样本的小批量进行操作。
    输入：
    - W：一个形状为 (D, C) 的 numpy 数组，包含权重。
    - X：一个形状为 (N， D) 的 numpy 数组，包含一个数据小批量。
    - y：一个形状为 (N,) 的 numpy 数组，包含训练标签；y[i] = c 表示 X[i] 的标签为 c，其中 0 <= c < C。
    - reg：（浮点数）正则化强度
    返回一个元组，包含：
    - 单个浮点数形式的损失值
    - 关于权重 W 的梯度；与 W 形状相同的数组
    """
    # Initialize the loss and gradient to zero.
    loss = 0.0
    dW = np.zeros_like(W) # dW 是 W 的梯度，形状和 W 相同，所以创造一个全0的梯度dw

    # compute the loss and the gradient
    num_classes = W.shape[1]  #类别数
    num_train = X.shape[0]    #批大小
    for i in range(num_train):
        #1.计算分数 (Scores)
        scores = X[i].dot(W)

        #2. 数值稳定性处理:将所有分数都减去该样本的最大分数，保证都是负的，这样计算之后不会超过1
        scores -= np.max(scores)
        # 3. 计算概率 (C,)
        exp_scores = np.exp(scores)
        # 4. 归一化 (C,) / (scalar) -> (C,)
        p = exp_scores / np.sum(exp_scores)
        # 5. 计算损失 (提取正确类别的概率并取负对数)
        loss += -np.log(p[y[i]])
        
        #############################################################################
        # TODO:计算损失函数的梯度，并将其存储在 dW 中。#与其先计算损失再计算导数，不如在计算损失的同时计算导数，
        # 这样可能更简单。因此，您可能需要修改上面的一些代码来计算梯度。
        #############################################################################
    
        # 1. 计算分数梯度 (dL/ds) (形状 C,)
        #p 是一个形状为 (C,) 的 NumPy 数组，它存储了第 i个样本属于每个类别 j 的预测概率 
        # 。p.copy() 创建了数组 p 的一个独立副本，并将其赋值给 grad_scores
        grad_scores = p.copy()     # 为每个i创建p的副本
        grad_scores[y[i]] -= 1     # ，只给预测正确的pi分数-1，对于所有错误的类别，梯度就是pj；对于那一个正确的类别，梯度是pj-1

        # 2. 分类器需要损失函数对w权重的梯度。等于分数对权重的梯度诚意损失函数对于分数的梯度。grad_scores就是分数对损失的梯度
        # (D, 1) 乘以 (1, C) -> (D, C)
        # 我们把 X[i] (D,) 变成 (D, 1)，用reshape（-1，1），reshape（1，-1）把grad_scores变成（1，C）,梯度公式 dW[d, c] = X[i][d] * grad_scores[c]
        dW += X[i].reshape(-1, 1).dot(grad_scores.reshape(1, -1))
        #因为梯度是函数上升最快的，所以梯度是负的代表损失函数在变小

        
    # 5.求平均损失和平均梯度
    loss /= num_train
    dW /= num_train
    #b=reg * np.sum(W * W)
    # 6. 加上正则化项,reg是超参数
    loss += reg * np.sum(W * W) #计算 W 矩阵中每一个元素的平方和
    dW += 2 * reg * W  # 在原来的基础上额外加上正则化项的梯度，W的平方求导

    return loss, dW


def softmax_loss_vectorized(W, X, y, reg):
    """
    Softmax loss function, vectorized version.

    Inputs and outputs are the same as softmax_loss_naive.
    """
    # Initialize the loss and gradient to zero.
    loss = 0.0
    dW = np.zeros_like(W)
    num_train = X.shape[0]

    #############################################################################
    # TODO:                                                                     #
    # 实现 softmax 损失的向量化版本,将结果存储在 loss 中                           #
    #############################################################################
    
    # 1. 计算所有分数 (N, D) @ (D, C) -> (N, C)
    scores = X.dot(W) #直接计算出所有 N 个样本的分数矩阵 (N, C
    
    # 2. 数值稳定性处理 (N, C) - (N, 1) -> (N, C)
    #    np.max(scores, axis=1) 会得到 (N,)，keepdims=True 让它保持 (N, 1)
    scores -= np.max(scores, axis=1, keepdims=True)
    
    # 3. 计算概率 (N, C)
    exp_scores = np.exp(scores)
    # 4. 归一化 (N, C) / (N, 1) -> (N, C)
    p = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
    # 5. 计算损失，花式索引
    correct_class_probs = p[range(num_train), y]
    #我们先看 probs[...] 里的两个参数：
    # probs：是我们刚算出的 (N, C) 概率矩阵（(500, 10)）。
    # range(num_train)：这会生成一个行索引列表 [0, 1, 2, 3, ..., 499]。
    # y：这是我们的标签数组，形状是 (N,)（(500,)）。它包含了每一行我们想要的那个列索引。
    # 例如, y 可能是 [1, 5, 0, 3, ...]，意思是第 0 个样本的正确答案是类别 1（车）
    # 然后一次性把所有对应的元素都取出来：
    # 取 probs 在 (第 0 行, 第 y[0] 列) 的值 (e.g., probs[0, 1])
    log_probs = -np.log(correct_class_probs)
    loss = np.sum(log_probs)

    #############################################################################
    # TODO:                                                                     #
    #  实现 softmax 损失的向量化梯度版本将结果存储在dW中                           #
    #与其从头开始计算梯度，不如复用一些您在计算损失时用到的中间值，这样可能会更容易。  #                                                                 #
    #############################################################################
    # 1. 计算分数梯度 (dL/ds) (N, C)
    #    这和朴素版推导一样：grad_scores = p - 1
    grad_scores = p.copy()  
    grad_scores[range(num_train), y] -= 1

    # 2. 计算权重梯度 (dL/dW) (D, N) @ (N, C) -> (D, C)
    #    dL/dW = X^T @ (dL/ds)
    dW = X.T.dot(grad_scores)
    #求平均损失和平均梯度
    loss /= num_train
    dW /= num_train

    # 6. 加上正则化项
    loss += reg * np.sum(W * W)
    dW += 2 * reg * W
    return loss, dW
