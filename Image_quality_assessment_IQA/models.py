import math

import torch
import torch.nn as nn
import torch.utils.model_zoo as model_zoo
from torch.nn import functional as F

model_urls = {
    # 迁移学习使用URL，直接下载
    'resnet18': 'https://download.pytorch.org/models/resnet18-5c106cde.pth',
    'resnet34': 'https://download.pytorch.org/models/resnet34-333f7ec4.pth',
    'resnet50': 'https://download.pytorch.org/models/resnet50-19c8e357.pth',
    'resnet101': 'https://download.pytorch.org/models/resnet101-5d3b4d8f.pth',
    'resnet152': 'https://download.pytorch.org/models/resnet152-b121ed2d.pth',
}


# 超参数网络：输出质量评价网络各全连接层的权重和偏置
class SelfAdapt_Net(nn.Module):
    """HyperIQA 超网络。TargetNet 的 5 层权重/偏置由本网络按图像动态生成。"""

    def __init__(self, lda_out_channels, hyper_in_channels, target_in_size, target_fc1_size,
                 target_fc2_size, target_fc3_size, target_fc4_size, feature_size):
        super(SelfAdapt_Net, self).__init__()

        self.hyperInChn = hyper_in_channels
        self.target_in_size = target_in_size      # 224x224
        self.f1, self.f2 = target_fc1_size, target_fc2_size
        self.f3, self.f4 = target_fc3_size, target_fc4_size
        self.feature_size = feature_size          # 7x7

        self.res = resnet50_backbone(lda_out_channels, target_in_size, pretrained=True)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # 把 resnet 的 2048 通道特征压缩到 hyperInChn，输出 [B,112,7,7]
        self.conv1 = nn.Sequential(
            nn.Conv2d(2048, 1024, 1), nn.ReLU(inplace=True),
            nn.Conv2d(1024, 512, 1), nn.ReLU(inplace=True),
            nn.Conv2d(512, self.hyperInChn, 1), nn.ReLU(inplace=True),
        )

        # 超网络主体：fc1~fc4 的权重由卷积生成、偏置由全连接生成，fc5 两者皆由全连接生成。
        # 用 setattr 建模块可保持 state_dict 键名（fc1w_conv / fc1b_fc ...）与原实现一致。
        self.fc_layers = [(self.f1, self.target_in_size), (self.f2, self.f1),
                          (self.f3, self.f2), (self.f4, self.f3)]
        for idx, (out_size, in_size) in enumerate(self.fc_layers, 1):
            setattr(self, f'fc{idx}w_conv', nn.Conv2d(
                self.hyperInChn, int(out_size * in_size / feature_size ** 2), 3, padding=1))
            setattr(self, f'fc{idx}b_fc', nn.Linear(self.hyperInChn, out_size))
        self.fc5w_fc = nn.Linear(self.hyperInChn, self.f4)
        self.fc5b_fc = nn.Linear(self.hyperInChn, 1)

        # Kaiming 初始化（正态分布、均值 0、标准差 sqrt(2/n)），有利于收敛
        for name, module in self.named_children():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(module.weight.data)

    def forward(self, img):
        res_out = self.res(img)

        # 目标网络输入向量 [B,224,1,1]
        target_in_vec = res_out['target_in_vec'].view(-1, self.target_in_size, 1, 1)
        # 超网络输入特征 [B,2048,7,7] -> [B,112,7,7]
        hyper_in_feat = self.conv1(res_out['hyper_in_feat']).view(
            -1, self.hyperInChn, self.feature_size, self.feature_size)
        pooled = self.pool(hyper_in_feat).squeeze()

        out = {'target_in_vec': target_in_vec}
        for idx, (out_size, in_size) in enumerate(self.fc_layers, 1):
            out[f'target_fc{idx}w'] = getattr(self, f'fc{idx}w_conv')(hyper_in_feat).view(
                -1, out_size, in_size, 1, 1)
            out[f'target_fc{idx}b'] = getattr(self, f'fc{idx}b_fc')(pooled).view(-1, out_size)
        out['target_fc5w'] = self.fc5w_fc(pooled).view(-1, 1, self.f4, 1, 1)
        out['target_fc5b'] = self.fc5b_fc(pooled).view(-1, 1)
        out['feat_maps'] = res_out['feat_maps']
        return out


# 质量评价网络：接收超网络生成的参数，做 5 层全连接回归
class TargetNet(nn.Module):
    """Target network for quality prediction."""

    def __init__(self, paras):
        super(TargetNet, self).__init__()
        self.l1 = nn.Sequential(TargetFC(paras['target_fc1w'], paras['target_fc1b']), nn.Sigmoid())
        self.l2 = nn.Sequential(TargetFC(paras['target_fc2w'], paras['target_fc2b']), nn.Sigmoid())
        self.l3 = nn.Sequential(TargetFC(paras['target_fc3w'], paras['target_fc3b']), nn.Sigmoid())
        self.l4 = nn.Sequential(TargetFC(paras['target_fc4w'], paras['target_fc4b']), nn.Sigmoid(),
                                TargetFC(paras['target_fc5w'], paras['target_fc5b']))

    def forward(self, x):
        q = F.dropout(self.l1(x))
        q = self.l3(self.l2(q))
        return self.l4(q).squeeze()


# 全连接层，权重与偏置来自超网络（batch 内每张图各不相同，故用组卷积实现）
class TargetFC(nn.Module):
    def __init__(self, weight, bias):
        super(TargetFC, self).__init__()
        self.weight = weight
        self.bias = bias

    def forward(self, input_):
        batch, channels, height, width = input_.shape
        input_re = input_.view(-1, batch * channels, height, width)
        weight_re = self.weight.view(self.weight.shape[0] * self.weight.shape[1],
                                     self.weight.shape[2], self.weight.shape[3],
                                     self.weight.shape[4])
        bias_re = self.bias.view(self.bias.shape[0] * self.bias.shape[1])
        out = F.conv2d(input=input_re, weight=weight_re, bias=bias_re,
                       groups=self.weight.shape[0])
        return out.view(batch, self.weight.shape[1], height, width)


# ResNet-50 的残差块
class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        return self.relu(out + residual)


# ResNet-50 骨架 + LDA（局部失真感知）模块
class ResNetBackbone(nn.Module):
    # (输入通道, 中间通道, 池化后网格边长)：分别对应 layer1~layer3 的 56/28/14 → 8/4/2
    LDA_SPECS = [(256, 16, 8), (512, 32, 4), (1024, 64, 2)]

    def __init__(self, lda_out_channels, in_chn, block, layers, num_classes=1000):
        super(ResNetBackbone, self).__init__()
        self.inplanes = 64
        # stage0: [B,3,224,224] -> [B,64,56,56]
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        # stage1~4 输出通道 256/512/1024/2048，下采样到 56/28/14/7
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        # LDA：每个 stage 做 1x1 卷积 + 固定池化后接全连接，汇总为 lda_out_channels 维
        for idx, (cin, cmid, grid) in enumerate(self.LDA_SPECS, 1):
            setattr(self, f'lda{idx}_pool', nn.Sequential(
                nn.Conv2d(cin, cmid, kernel_size=1, stride=1, padding=0, bias=False),
                nn.AvgPool2d(7, stride=7)))
            setattr(self, f'lda{idx}_fc', nn.Linear(cmid * grid * grid, lda_out_channels))
        self.lda4_pool = nn.AvgPool2d(7, stride=7)
        self.lda4_fc = nn.Linear(2048, in_chn - lda_out_channels * 3)

        # 卷积层用正态分布初始化（保持各层输出方差一致），BN 置为单位变换
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

        # LDA 分支用 Kaiming 初始化（不被 ImageNet 权重覆盖，故需单独初始化）
        for name in ('lda1_pool', 'lda2_pool', 'lda3_pool'):
            nn.init.kaiming_normal_(getattr(self, name)._modules['0'].weight.data)
        for name in ('lda1_fc', 'lda2_fc', 'lda3_fc', 'lda4_fc'):
            nn.init.kaiming_normal_(getattr(self, name).weight.data)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )
        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * block.expansion
        # 每个 stage 首块为 Conv Block（带下采样），其余为 Identity Block
        layers += [block(self.inplanes, planes) for _ in range(1, blocks)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        feat_1 = x

        # 与论文的 LDA 等价，但先池化再展平，显存占用低得多
        lda_1 = self.lda1_fc(self.lda1_pool(x).view(x.size(0), -1))
        x = self.layer2(x)
        feat_2 = x
        lda_2 = self.lda2_fc(self.lda2_pool(x).view(x.size(0), -1))
        x = self.layer3(x)
        feat_3 = x
        lda_3 = self.lda3_fc(self.lda3_pool(x).view(x.size(0), -1))
        x = self.layer4(x)
        feat_4 = x
        lda_4 = self.lda4_fc(self.lda4_pool(x).view(x.size(0), -1))

        # 拼接后恰好为 [B, in_chn]（默认 224 维）
        return {
            'hyper_in_feat': x,
            'target_in_vec': torch.cat((lda_1, lda_2, lda_3, lda_4), 1),
            # 多层次特征图（layer1~layer4），供 Transformer 融合模块使用
            'feat_maps': [feat_1, feat_2, feat_3, feat_4],
        }


def resnet50_backbone(lda_out_channels, in_chn, pretrained=False, **kwargs):
    """构造带 LDA 的 ResNet-50；pretrained=True 时载入 ImageNet 权重。"""
    model = ResNetBackbone(lda_out_channels, in_chn, Bottleneck, [3, 4, 6, 3], **kwargs)
    if pretrained:
        save_model = model_zoo.load_url(model_urls['resnet50'], model_dir='models/')
        model_dict = model.state_dict()
        state_dict = {k: v for k, v in save_model.items() if k in model_dict.keys()}
        model_dict.update(state_dict)
        model.load_state_dict(model_dict)
    return model
