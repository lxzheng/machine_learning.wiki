原文：

https://github.com/tensorflow/tensorflow/blob/master/tensorflow/docs_src/install/install_windows.md

https://tflearn.org/installation/

初稿:2017.06.03; 修改:2017.11.17

# 在Windows上安装TensorFlow

本指南介绍如何在Windows上安装TensorFlow。

## 确定要安装哪种类型的TensorFlow

您必须选择以下类型的TensorFlow之一来安装：

  * **CPU 版本的TensorFlow** 。 如果您的系统没有NVIDIA®GPU，则必须安装此版本。 请注意，此版本的TensorFlow通常会更容易安装（通常在5或10分钟内），因此即使您有NVIDIA GPU，我们建议先安装此版本。
  * **带GPU支持的TensorFlow**. TensorFlow程序通常在GPU上比在CPU上运行得更快。 因此，如果您的系统具有满足以下所示先决条件的NVIDIA®GPU，并且您需要运行性能关键型应用程序，则应最终安装此版本。

### 运行带GPU支持的TensorFlow的要求

如果您使用本指南介绍的机制之一来安装具有GPU支持的TensorFlow，则系统上必须安装以下NVIDIA软件：

* CUDA®Toolkit 9.0以上 有关详细信息，请参阅NVIDIA的文档确保将相关的Cuda %PATH%附加到%PATH%环境变量中，如NVIDIA文档所述。
* 与CUDA Toolkit 相关的NVIDIA驱动程序 384.x 或更新。
* cuDNN 7.2 及更高版本 有关详细信息，请参阅NVIDIA的文档 。 请注意，cuDNN通常安装在与其他CUDA DLL不同的位置。 确保将您安装cuDNN DLL的目录添加到%PATH%环境变量中。
* 具有CUDA Compute Capability 3.0或更高版本的GPU卡。 有关支持的GPU卡的列表，请参阅NVIDIA文档 。

如果您有较早版本的上述软件包，请升级到指定的版本。

## 确定如何安装TensorFlow

您必须选择安装TensorFlow的机制。 支持的选择如下：

 * "native" pip
 * Anaconda ([@lxzheng](https://github.com/lxzheng)推荐使用，不会对系统产生干扰)

Native pip将TensorFlow直接安装在您的系统上，而不使用虚拟环境。 由于pip本地安装没有封闭在单独的容器中，pip安装可能会干扰
系统上的其他基于Python的安装。 但是，如果你了解pip和你的Python环境，一个pip安装通常只需要一个命令！ 此外，如果你安装pip，用户可以从任何目录运行TensorFlow程序。

在Anaconda中，您可以使用conda创建虚拟环境。但是，在Anaconda内部，我们建议您使用`pip install`命令安装TensorFlow，而不是`conda install`命令。

**注意: ** conda包是基于社区支持的，非tensorflow官方正式支持。也就是说，TensorFlow团队既不测试也不维护这个conda包。使用该包，您须自行承担风险。

## 使用pip安装

如果您的计算机上未安装以下版本的Python，请先安装：

   * [Python 3.5.x from python.org]（https://www.python.org/downloads/release/python-352/）

在Windows上TensorFlow只支持的3.5.x版本的Python。请注意，Python 3.5.x附带pip3程序包管理器，它将用于安装TensorFlow。

要安装TensorFlow，请启动终端。 然后在该终端中执行相应的<tt> pip3 install </tt>命令。 安装CPU版本的TensorFlow，输入以下命令：

<pre> C：\> <b> pip3 install --upgrade tensorflow </b> </pre>

要安装GPU版本的TensorFlow，请输入以下命令：

<pre> C：\> <b> pip3 install --upgrade tensorflow-gpu </b> </pre>

## 使用Anaconda安装

** Anaconda安装是社区支持的，TensorFlow没有正式支持。 **

采取以下步骤在Anaconda环境中安装TensorFlow：

  1.按照[Anaconda下载网站](https://www.continuum.io/downloads) 说明进行操作，下载并安装Anaconda。
    (经[@lxzheng](https://github.com/lxzheng)测试，也可以使用[Miniconda](https://conda.io/miniconda.html)，它仅包含conda和python，而不是完整发行包，使用Miniconda可以减少下载时间，降低磁盘占用空间）

  2.执行以下命令创建一个名为<tt> tensorflow </tt>的conda环境：

     <pre> C：\> <b> conda create -n tensorflow python = 3.5 </b> </pre>

  3.执行以下命令激活conda环境：
    <pre>C:\> <b>activate tensorflow</b>
     (tensorflow)C:\>  # 你的提示应该会不一样 </pre>
  4.发出相应的命令在您的conda内安装TensorFlow环境。要安装仅限CPU版本的TensorFlow，请输入以下命令：

     <pre>(tensorflow)C:\> <b>pip install --ignore-installed --upgrade tensorflow </b> </pre>

     要安装TensorFlow的GPU版本，请输入以下命令
     （单行）：
     <pre>(tensorflow)C:\> <b>pip install --ignore-installed --upgrade tensorflow-gpu</b> </pre>

## 验证您的安装

启动一个终端

如果您通过Anaconda安装，请激活您的Anaconda环境。

从你的shell调用python：

<pre>$ <b>python</b></pre>

在python交互式shell中输入以下短程序：
```python
>>> import tensorflow as tf
>>> hello = tf.constant('Hello, TensorFlow!')
>>> sess = tf.Session()
>>> print(sess.run(hello))
```

如果系统输出以下内容，则可以开始写TensorFlow程序：

<pre>Hello, TensorFlow!</pre>


如果您是TensorFlow的新手，请参阅 TensorFlow入门教程。

## Jupyter Notebook安装
Jupyter Notebook是一个基于浏览器为基础的在线交互式代码编辑器，它能够方便的用于python和tensorflow的学习。它的安装很简单
```
python3 -m pip install --upgrade pip
python3 -m pip install jupyter
```
运行Jupyter Notebook
```
jupyter notebook
```

## TFlearn安装
在TensorFlwor安装好之后，TFlearn安装很简单
```
pip install tflearn
```
测试
在python交互式shell中输入以下语句：
```python
>>> import tflearn
```
如果出现以下关于curses库的错误
```
import tflearn curses is not supported on this machine (please install/reinstall curses for an optimal experience)
```
这可以通过安装curses库解决：

1、如果没安装wheel，首先通过pip命令安装wheel 
```
pip3 install wheel
```
2、从https://www.lfd.uci.edu/~gohlke/pythonlibs/ 下载curses‑2.2‑cp35‑none‑win_amd64.whl包

3、安装curses
```
pip3 curses‑2.2‑cp35‑none‑win_amd64.whl
```

## 其他问题
如果系统输出错误信息而不是以上信息，请参阅[常见安装问题]（＃common_installation_problems）。

我们依靠Stack Overflow来记录TensorFlow安装问题及其补救措施。 下表包含Stack Overflow一些常见安装问题的链接。
如果您遇到错误消息或其他安装问题未列在下表中，请搜索Stack Overflow。 如果在Stack Overflow没有找到错误消息，请在Stack Overflow上提出一个新的问题并指定`tensorflow`标签。

<table>
<tr> <th>Stack Overflow Link</th> <th>Error Message</th> </tr>

<tr>
  <td><a href="https://stackoverflow.com/q/41007279">41007279</a></td>
  <td>
  <pre>[...\stream_executor\dso_loader.cc] Couldn't open CUDA library nvcuda.dll</pre>
  </td>
</tr>

<tr>
  <td><a href="https://stackoverflow.com/q/41007279">41007279</a></td>
  <td>
  <pre>[...\stream_executor\cuda\cuda_dnn.cc] Unable to load cuDNN DSO</pre>
  </td>
</tr>

<tr>
  <td><a href="http://stackoverflow.com/q/42006320">42006320</a></td>
  <td><pre>ImportError: Traceback (most recent call last):
File "...\tensorflow\core\framework\graph_pb2.py", line 6, in <module>
from google.protobuf import descriptor as _descriptor
ImportError: cannot import name 'descriptor'</pre>
  </td>
</tr>

<tr>
  <td><a href="https://stackoverflow.com/q/42011070">42011070</a></td>
  <td><pre>No module named "pywrap_tensorflow"</pre></td>
</tr>

<tr>
  <td><a href="https://stackoverflow.com/q/42217532">42217532</a></td>
  <td>
  <pre>OpKernel ('op: "BestSplits" device_type: "CPU"') for unknown op: BestSplits</pre>
  </td>
</tr>

<tr>
  <td><a href="https://stackoverflow.com/q/43134753">43134753</a></td>
  <td>
  <pre>The TensorFlow library wasn't compiled to use SSE instructions</pre>
  </td>
</tr>


</table>
