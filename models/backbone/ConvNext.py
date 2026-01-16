
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import trunc_normal_, DropPath


class Block(nn.Module):
    r"""ConvNext Block
    Using depthwise convolution(spatial filtering per channel) followed by poinwise convolution(channel mixing).
    >> Combines information accross channels at a single point enabling deeper more complex, feature learning.
    Args:
        dim(int): Number of input channels.
        drop_path(float): Stochastic Depth rate. Default: 0.0
        layer_scale_init_value(float): Init value for layer scale. Default: 1e-6
    """
    def __init__(
            self,
            dim,
            drop_path=0.,
            layer_scale_init_value= 1e-6
    ):
        super().__init__()
        self.dwconv= nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm= nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1= nn.Linear(dim, 4*dim)
        self.act= nn.GELU()
        self.pwconv2= nn.Linear(4*dim, dim)
        self.gamma= nn.Parameter(layer_scale_init_value * torch.ones((dim)),
                                 requires_grad=True) if layer_scale_init_value > 0 else None
        self.drop_path= DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self,x):
        input= x
        x= self.dwconv(x)
        x= x.permute(0,2,3,1) # (N, C, H, W) -> (N, H, W, C)
        x= self.norm(x)
        x= self.pwconv1(x)
        x= self.act(x)
        x= self.pwconv2(x)

        if self.gamma is not None:
            x= self.gamma * x
        x= x.permute(0, 3, 1, 2) # (N, H, W, C) -> (N, C, H, W)

        x= input + self.drop_path(x)
        return x
    

class LayerNorm(nn.Module):
    r"""LayerNorm in this context supports two data formats, based on the ordering of the input dimensions.
    channels_last(default) corresponds to inputs with shape(batch_size, height, width, channels).
    Channels_first corresponds to inputs with shape (batch_size, channels, height, width)
    """

    def __init__(
            self,
            normalized_shape,
            eps=1e-6,
            data_format= "channels_last"
    ):
        super().__init__()
        self.weight= nn.Parameter(torch.ones(normalized_shape))
        self.bias= nn.Parameter(torch.zeros(normalized_shape))
        self.eps= eps
        self.data_format= data_format
        if self.data_format not in ["channels_first", "channels_last"]:
            raise NotImplementedError
        self.normalized_shape= (normalized_shape, )

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            mu= x.mean(1, keepdim=True)
            var= (x - mu).pow(2).mean(1, keepdim=True)
            x= (x-mu) / torch.sqrt(var + self.eps)
            x= self.weight[:, None, None] * x + self.bias[:, None, None]
            return x
        

class ConvNext(nn.Module):
    r"""ConvNext implementation
    Args:
    in_channels(int): Nummber of input image channels.Default:3
    num_classes(int): Number of classes for classification head. Default: 5
    depths(int): Feature dimension at each stage. Default: [96,192,384,768]
    drop_path_rate(float): Stochastic depth rate. Default:0
    layer_scale_init_value(float): Init value for layer scale. Default: 1e-6
    head_init_scale(float): Init scaling value for classifier weights and biases. Default: 1
    """

    def __init__(
            self,
            in_channels= 3,
            num_classes= 5,
            depths= [3, 3, 9, 3],
            dims=[96, 192, 384, 768],
            drop_path_rate= 0.,
            layer_scale_init_value= 1e-6,
            head_init_scale= 1,
            **kwargs,
    ):
        super().__init__()

        self.downsample_layers= nn.ModuleList() 
        #stem and 3 intermediate downsampling conv layers
        stem= nn.Sequential(
            nn.Conv2d(in_channels, dims[0], kernel_size=4, stride=4),
            LayerNorm(dims[0], eps=1e-6, data_format="channels_first")
        )
        self.downsample_layers.append(stem)

        for i in range(3):
            downsample_layer= nn.Sequential(
                LayerNorm(dims[i], eps=1e-6, data_format="channels_first"),
                nn.Conv2d(dims[i], dims[i+1], kernel_size=2, stride=2), 
            )
            self.downsample_layers.append(downsample_layer)
        
        # 4 feature resolution stages, each consisting of multiple residual blocks
        self.stages= nn.ModuleList()
        dp_rates=[x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur= 0
        for i in range(4):
            stage= nn.Sequential(
                *[Block(dim=dims[i], drop_path=dp_rates[cur + j],
                        layer_scale_init_value=layer_scale_init_value)
                        for j in range(depths[i])]
            )
            self.stages.append(stage)
            cur+= depths[i]

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            trunc_normal_(m.weight, std=.02)
            nn.init.constant_(m.bias, 0)

    def forward_features(self, x):
        features= []
        for i in range(4):
            x= self.downsample_layers[i](x)
            x= self.stages[i] (x)
            features.append(x)
        return features # global average pooling, (N, C, H, W) -> (N, C)

    def forward(self, x):
        features= self.forward_features(x)
        return features


def implementation(pretrained=True, **kwargs):
    # model= ConvNext(depths=[3, 3, 27, 3], dims=[96, 192, 384, 768], **kwargs)
    model = ConvNext(depths=[3, 3, 9, 3], dims=[96, 192, 384, 768], **kwargs)


    if pretrained:
        # checkpoint= torch.load(kwargs['checkpoint'], map_location="cpu")
        convnext_tiny_1k_model= "https://dl.fbaipublicfiles.com/convnext/convnext_tiny_1k_224_ema.pth"

        # convnext_base_22k_model= "https://dl.fbaipublicfiles.com/convnext/convnext_base_22k_224.pth"
        checkpoint= torch.hub.load_state_dict_from_url(url=convnext_tiny_1k_model, map_location="cpu")   

        model_dict= model.state_dict()
        pretrained_dict= {}
        unmatched_pretraining_dict= {}
        for k, v in checkpoint['model'].items():
            if k in model_dict:
                pretrained_dict[k]= v 
            else:
                unmatched_pretraining_dict[k]= v
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
        print("Succesfully loaded pretrained %d paras, and %d paras are unmatched."
              %(len(pretrained_dict.keys()), len(unmatched_pretraining_dict.keys())))
        print("Unmatched pretrained paras are: \n", unmatched_pretraining_dict.keys())
    
    return model


if __name__ == "__main__":
    model= implementation(True)

    rgb= torch.rand((2, 3, 256, 256))
    out= model(rgb)
    print(len(out))
    for i, ft in enumerate(out):
        print(i, ft.shape)