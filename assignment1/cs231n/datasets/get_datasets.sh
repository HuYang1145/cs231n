# cd cs231n/datasets
if [ ! -d "cifar-10-batches-py" ]; then
  # 原来的: wget http://... -O cifar-10-python.tar.gz
  # 改成: curl http://... -o cifar-10-python.tar.gz (注意 -O 变成了 -o)
  curl http://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz -o cifar-10-python.tar.gz

  tar -xzvf cifar-10-python.tar.gz
  rm cifar-10-python.tar.gz

  # 原来的: wget http://...
  # 改成: curl http://... -O (注意这里是大写 -O, 表示按原文件名保存)
  curl http://cs231n.stanford.edu/imagenet_val_25.npz -O
fi
# cd ../..