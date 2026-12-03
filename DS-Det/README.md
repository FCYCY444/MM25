# DS-Det
This is the official code (based on Pytorch framework) for the paper "DS-Det: Single-Query Paradigm and Attention Disentangled Learning for Flexible Object Detection".

## DS-Det in Videos Detection

* Detecting objects with dynamic and dense objects:
  
<div align=center>
<img src="resources/1_00_00_00-00_00_30.gif" width="90%"/>
</div>

* Detection with small and blurry objects:
  
<div align=center>
<img src="resources/2_00_00_00-00_00_30.gif" width="90%"/>
</div>

* Detection with small cars:
  
<div align=center>
<img src="resources/3_00_00_00-00_00_30.gif" width="90%"/>
</div>

## Highlight

* A flexible transformer-based detector, enhancing the model’s detection flexibility;

* Designing a novel Attention Disentangled Decoder (ADD), addressing the issues of “query ambiguity” and “ROT” and significantly improving decoder efficiency;

* Improving the decoder inference speed by +34.8%;

## Framework

![framework](resources/DS-Det.png)


## Pretrained Models

Models and performance on COCO val2017:

| Model | Backbone | Epochs | AP | AP50 | AP75 | APs | APm | APl| Checkpoint | 
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |:---: |:---: |
| DS-Det | ResNet50 | 12 | 50.5 | 67.5 | 55.1 | 34.3 | 54.6 | 64.5 | [chk](https://pan.baidu.com/s/19d7Gyva66zLOHgxudh74qQ?pwd=1234) | 
| DS-Det | ResNet50 | 24 | 51.3 | 68.4 | 55.9 | 35.5 | 54.8 |65.7 | [chk](https://pan.baidu.com/s/1xkl6bMEi-1aai1W9x1ltNQ?pwd=1234) |
| DS-Det | Strip-MLP-T | 12 | 52.8 | 70.1 | 57.6 | 35.7 | 56.8 | 67.4 | [chk](https://pan.baidu.com/s/1nIh4cDtAXKaxVQS3Ty-BSg?pwd=1234) | 
| DS-Det | Strip-MLP-T | 24 | 54.5 | 72.0 | 59.5 | 37.4 | 58.5 | 69.6 | [chk](https://pan.baidu.com/s/12jf8ctvedPsIDGGF9KSazQ?pwd=1234) |
| DS-Det | Strip-MLP-T | 36 | 55.0 | 72.5 | 60.0 | 38.4 | 58.9 | 69.9 | [chk](https://pan.baidu.com/s/1y44Datqtm9nq1md6qMaR4g?pwd=1234) |
| DS-Det | Swin-T | 12 | 52.7 | 70.2 | 57.6 | 36.3 | 56.4 | 67.7 | [chk](https://pan.baidu.com/s/1p5qHDV_a5uO_cx3TmJscFg?pwd=1234) |
| DS-Det | Swin-T | 24 | 54.4 | 71.9 | 59.3 | 39.1 | 58.1 | 69.2 | [chk](https://pan.baidu.com/s/1xaC-Ms3SjMblGwMX7rhtYA?pwd=1234) |
| DS-Det | Swin-T | 36 | 54.9 | 72.4 | 59.9 | 38.3 | 58.6 | 69.6 | [chk](https://pan.baidu.com/s/1xPgQrYAZ2ZBGyn9vAj47gw?pwd=1234) |
| DS-Det | Swin-L | 12 | 57.7 | 75.6 | 63.0 | 40.0 | 62.5 | 74.2 | [chk](https://pan.baidu.com/s/1dCl6GRMJxCRqpL70Px7TPQ?pwd=1234) |
| DS-Det | Swin-L | 24 | 58.2 | 76.1 | 63.6 | 41.6 | 62.7 | 74.2 | [chk](https://pan.baidu.com/s/1UCKVFdIzf41xpz896utbCQ?pwd=1234)
| DS-Det | VMamba-T | 12 | 54.4 | 72.0 | 59.2 | 38.8 | 58.2 |69.2 | [chk](https://pan.baidu.com/s/1-Lr-vc1JKNzTzlkqv-r7HQ?pwd=1234) |



## Citation
If you find our repo useful for your research, please consider citing our paper:

```
@inproceedings{cao2025dsdet,
  title={DS-Det: Single-Query Paradigm and Attention Disentangled Learning for Flexible Object Detection},
  author={Guiping, Cao and Xiangyuan, Lan Wenjian, Huang and Jianguo, Zhang and Dongmei, Jiang and  Yaowei Wang},
  booktitle={Proceedings of the 33rd ACM International Conference on Multimedia}
  year={2025},
}
```




## Acknowledgement

Our source codes are built on top of [Swin-Transformer](https://github.com/microsoft/Swin-Transformer), [Strip-MLP](https://github.com/Med-Process/Strip_MLP), and [DINO](https://github.com/IDEA-Research/DINO).
