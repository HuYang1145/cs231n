from builtins import range
from builtins import object
import numpy as np
from past.builtins import xrange
#这是一个 K-Nearest Neighbors (k-NN) 算法的 Python 实现。k-NN 是一种基本的机器学习算法，
# 它通过“记忆”所有训练数据来进行分类。当一个新数据点（测试点）需要被分类时，算法会找到训练集中与它“最接近”的 k 个邻居，
# 然后通过这些邻居的标签（类别）来“投票”，决定这个新数据点的标签。
# k-NN 是一个“懒惰学习”算法，它不需要在初始化时进行复杂的设置，真正的“学习”（即记忆数据）发生在 train 方法中。

class KNearestNeighbor(object):
    """ a kNN classifier with L2 distance """

    def __init__(self):
        pass

    def train(self, X, y):
        """
        Train the classifier. For k-nearest neighbors this is just
        memorizing the training data.

        Inputs:
        - X 一个形状为 (num_train, D) 的 NumPy 数组，包含训练数据，其中包含 num_train 个样本，每个样本的维度为 D。
        - y 一个形状为 (N,) 的 NumPy 数组，包含训练标签，其中 y[i] 是 X[i] 的标签。
        """
        self.X_train = X
        self.y_train = y

    def predict(self, X, k=1, num_loops=0):
        """
        Predict labels for test data using this classifier.

        Inputs:
        - X: A numpy array of shape (num_test, D) containing test data consisting
             of num_test samples each of dimension D.
        - k: The number of nearest neighbors that vote for the predicted labels.
        - num_loops: Determines which implementation to use to compute distances
          between training points and testing points.

        Returns:
        - y: A numpy array of shape (num_test,) containing predicted labels for the
          test data, where y[i] is the predicted label for the test point X[i].
        """
        if num_loops == 0:
            dists = self.compute_distances_no_loops(X)
        elif num_loops == 1:
            dists = self.compute_distances_one_loop(X)
        elif num_loops == 2:
            dists = self.compute_distances_two_loops(X)
        else:
            raise ValueError("Invalid value %d for num_loops" % num_loops)

        return self.predict_labels(dists, k=k)

    def compute_distances_two_loops(self, X):
        """
        Compute the distance between each test point in X and each training point
        in self.X_train using a nested loop over both the training data and the
        test data.

        输入：
        - X 一个形状为(num_test,D) 的 numpy 数组，包含测试数据。
        self.X_train的形状 (Shape) 是 (num_train, D)。
        返回值：
        - dists 一个形状为 (num_test, num_train) 的 numpy 数组，
        其中 dists[i, j] 是第 i 个测试点与第 j 个训练点之间的欧几里得距离。
        """
        num_test = X.shape[0]
        num_train = self.X_train.shape[0]
        dists = np.zeros((num_test, num_train))
        for i in range(num_test):
            for j in range(num_train):
                #####################################################################
                # TODO:                                                             #
                # Compute the l2 distance between the ith test point and the jth    #
                # training point, and store the result in dists[i, j]. You should   #
                # not use a loop over dimension, nor use np.linalg.norm().          #
                #####################################################################
                # 1. 计算两个向量的差
                diff = X[i] - self.X_train[j]    #它代表：1 个测试点和1 个训练点之间的差值。
                # 2. 计算差的平方
                sq_diff = np.square(diff)
                # 3. 对所有维度的平方差求和
                sum_sq_diff = np.sum(sq_diff)
                # 4. 开方得到 L2 距离
                dists[i, j] = np.sqrt(sum_sq_diff)
        return dists

    def compute_distances_one_loop(self, X):
        """
        Compute the distance between each test point in X and each training point
        in self.X_train using a single loop over the test data.

        Input / Output: Same as compute_distances_two_loops
        """
        num_test = X.shape[0]
        num_train = self.X_train.shape[0]
        dists = np.zeros((num_test, num_train))
        for i in range(num_test):
            #######################################################################
            # TODO:                                                               #
            # Compute the l2 distance between the ith test point and all training #
            # points, and store the result in dists[i, :].                        #
            # Do not use np.linalg.norm().                                        #
            #######################################################################

            diff = self.X_train - X[i]   #1 个测试点和所有 (num_train 个) 训练点之间的差值
            # 2. 对 (num_train, D) 矩阵的每个元素求平方
            sq_diff = np.square(diff)

            #这意味着，对于每一行 (axis=0)，我们把它所有的列 (axis=1) 的值加起来。
            #对于一个 (rows, cols) 的二维矩阵：axis=0 是第一个维度（rows 所在的维度）。
            # axis=1 是第二个维度（cols 所在的维度）。
            sum_sq_diff = np.sum(sq_diff, axis=1)

            #dists[i, :] 的完整意思是：“请给我 dists 矩阵的第 i 行，以及这一行的所有列。”
            dists[i, :] = np.sqrt(sum_sq_diff)
        return dists

    def compute_distances_no_loops(self, X):
        """
        Compute the distance between each test point in X and each training point
        in self.X_train using no explicit loops.

        Input / Output: Same as compute_distances_two_loops
        """
        num_test = X.shape[0]
        num_train = self.X_train.shape[0]
        dists = np.zeros((num_test, num_train))
        #########################################################################
        # TODO:                                                                 #
        # Compute the l2 distance between all test points and all training      #
        # points without using any explicit loops, and store the result in      #
        # dists.                                                                #
        #                                                                       #
        # You should implement this function using only basic array operations; #
        # in particular you should not use functions from scipy,                #
        # nor use np.linalg.norm().                                             #
        #                                                                       #
        # HINT: Try to formulate the l2 distance using matrix multiplication    #
        #       and two broadcast sums.                                         #
        #########################################################################
        # L2 距离的平方 (A-B)^2 = A^2 + B^2 - 2AB
        
        # 1. 计算 A^2 (X_test 的平方和)
        # X 是 (num_test, D), 对 axis=1 (维度D) 求和, 得到 (num_test,)
        test_sq = np.sum(np.square(X), axis=1) # 形状 (num_test,),沿列相加
        #测试集 X 中， 每一个 样本（每一行）的，所有 特征的，平方之和”

        # 2. 计算 B^2 (X_train 的平方和)
        # self.X_train 是 (num_train, D), 对 axis=1 (维度D) 求和, 得到 (num_train,)
        train_sq = np.sum(np.square(self.X_train), axis=1) # 形状 (num_train,)

        # 3. 计算 AB (矩阵乘法)
        dot_product = np.dot(X, self.X_train.T)
        #dot_product: 形状 (num_test, num_train)

        # 4. 组合: A^2 + B^2 - 2AB
        # test_sq 只是一个 (num_test,) 的向量。我们希望 test_sq[i] 的值能被加到第 i 行的所有列上。test放在行上
        # train_sq 只是一个 (num_train,) 的向量。我们希望 train_sq[j] 的值能被加到第 j 列的所有行上。train放在列上
        dists_sq = test_sq.reshape(num_test, 1) + train_sq.reshape(1, num_train) - 2 * dot_product
        
        # 5. 开方
        # 使用 np.maximum(0, ...) 来防止浮点数精度误差导致的微小负值
        dists = np.sqrt(np.maximum(0, dists_sq))
        return dists

    def predict_labels(self, dists, k=1):
        """
        Given a matrix of distances between test points and training points,
        predict a label for each test point.

        Inputs:
        - dists: A numpy array of shape (num_test, num_train) where dists[i, j]
          gives the distance betwen the ith test point and the jth training point.

        Returns:
        - y: A numpy array of shape (num_test,) containing predicted labels for the
          test data, where y[i] is the predicted label for the test point X[i].
        """
        num_test = dists.shape[0]
        y_pred = np.zeros(num_test)
        for i in range(num_test):
            # A list of length k storing the labels of the k nearest neighbors to
            # the ith test point.
            closest_y = []
            #########################################################################
            # TODO:                                                                 #
            # Use the distance matrix to find the k nearest neighbors of the ith    #
            # testing point, and use self.y_train to find the labels of these       #
            # neighbors. Store these labels in closest_y.                           #
            # Hint: Look up the function numpy.argsort.                             #
            #########################################################################
            # 1. 获取第 i 个测试点到所有训练点的距离
            #dist形状是 (num_test, num_train)。
            # 它有 num_test 行 (对应 i，即测试样本)。
            # 它有 num_train 列 (对应 j，即训练样本)。
            current_dists = dists[i, :] 
            
            # 2. 对距离进行排序，返回排序后的 *索引* (indices)
            sorted_indices = np.argsort(current_dists) #closest_y = self.y_train[k_nearest_indices
            
            # 3. 选取距离最近的 k 个索引
            k_nearest_indices = sorted_indices[:k] 
            #这是 Python 和 NumPy 的切片 (Slicing) 语法。
            #array[start:end] 表示“从 start 索引开始，取到 end 索引（但不包括 end）”。[:k] 是 [0:k] 的简写。
            
            # 4. 使用这些索引从 self.y_train 中获取对应的标签
            closest_y = self.y_train[k_nearest_indices]
            #它允许你使用一个索引数组（k_nearest_indices）去一个目标数组（self.y_train）中“批量挑选”元素。

            #########################################################################
            # TODO:                                                                 #
            # Now that you have found the labels of the k nearest neighbors, you    #
            # need to find the most common label in the list closest_y of labels.   #
            # Store this label in y_pred[i]. Break ties by choosing the smaller     #
            # label.                                                                #
            #########################################################################
            # 1. np.bincount 会统计 closest_y (必须是整数) 中每个值出现的次数
            #    例如 closest_y = [1, 0, 1, 2, 1], np.bincount 会返回 [1, 3, 1]
            #    (索引0出现1次, 索引1出现3次, 索引2出现1次)
            label_counts = np.bincount(closest_y)
            # 2. np.argmax 返回最大值的 *索引*。
            #    在 [1, 3, 1] 中，最大值是 3，它的索引是 1。这个索引 1 正是我们要的标签。
            #    如果平局，例如 [2, 2], np.argmax 会返回第一个最大值的索引，即 0
            #    这自动满足了“选择较小标签”的平局规则。
            y_pred[i] = np.argmax(label_counts)

        return y_pred
