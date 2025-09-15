from typing import Union, Type, List, Tuple

import torch
from dynamic_network_architectures.architectures.abstract_arch import (
    AbstractDynamicNetworkArchitectures,
    test_submodules_loadable,
)
from dynamic_network_architectures.building_blocks.helper import convert_conv_op_to_dim
from dynamic_network_architectures.building_blocks.plain_conv_encoder import PlainConvEncoder
from dynamic_network_architectures.building_blocks.residual import BasicBlockD, BottleneckD
from dynamic_network_architectures.building_blocks.residual_encoders import ResidualEncoder
from dynamic_network_architectures.building_blocks.unet_decoder import UNetDecoder
from dynamic_network_architectures.building_blocks.unet_residual_decoder import UNetResDecoder
from dynamic_network_architectures.initialization.weight_init import InitWeights_He
from dynamic_network_architectures.initialization.weight_init import init_last_bn_before_add_to_0

# NEW
from dynamic_network_architectures.building_blocks.new.vss3d_bottleneck import VSS3DBottleneck
from dynamic_network_architectures.building_blocks.new.dcr_encoder import DCREncoder

from torch import nn
from torch.nn.modules.conv import _ConvNd
from torch.nn.modules.dropout import _DropoutNd


class PlainConvUNet(AbstractDynamicNetworkArchitectures):
    def __init__(
        self,
        input_channels: int,
        n_stages: int,
        features_per_stage: Union[int, List[int], Tuple[int, ...]],
        conv_op: Type[_ConvNd],
        kernel_sizes: Union[int, List[int], Tuple[int, ...]],
        strides: Union[int, List[int], Tuple[int, ...]],
        n_conv_per_stage: Union[int, List[int], Tuple[int, ...]],
        num_classes: int,
        n_conv_per_stage_decoder: Union[int, Tuple[int, ...], List[int]],
        conv_bias: bool = False,
        norm_op: Union[None, Type[nn.Module]] = None,
        norm_op_kwargs: dict = None,
        dropout_op: Union[None, Type[_DropoutNd]] = None,
        dropout_op_kwargs: dict = None,
        nonlin: Union[None, Type[torch.nn.Module]] = None,
        nonlin_kwargs: dict = None,
        deep_supervision: bool = False,
        nonlin_first: bool = False,
    ):
        """
        nonlin_first: if True you get conv -> nonlin -> norm. Else it's conv -> norm -> nonlin
        """
        super().__init__()

        self.key_to_encoder = "encoder.stages"  # Contains the stem as well.
        self.key_to_stem = "encoder.stages.0"
        self.keys_to_in_proj = (
            "encoder.stages.0.0.convs.0.all_modules.0",
            "encoder.stages.0.0.convs.0.conv",  # duplicate of above
        )

        if isinstance(n_conv_per_stage, int):
            n_conv_per_stage = [n_conv_per_stage] * n_stages
        if isinstance(n_conv_per_stage_decoder, int):
            n_conv_per_stage_decoder = [n_conv_per_stage_decoder] * (n_stages - 1)
        assert len(n_conv_per_stage) == n_stages, (
            "n_conv_per_stage must have as many entries as we have "
            f"resolution stages. here: {n_stages}. "
            f"n_conv_per_stage: {n_conv_per_stage}"
        )
        assert len(n_conv_per_stage_decoder) == (n_stages - 1), (
            "n_conv_per_stage_decoder must have one less entries "
            f"as we have resolution stages. here: {n_stages} "
            f"stages, so it should have {n_stages - 1} entries. "
            f"n_conv_per_stage_decoder: {n_conv_per_stage_decoder}"
        )
        self.encoder = PlainConvEncoder(
            input_channels,
            n_stages,
            features_per_stage,
            conv_op,
            kernel_sizes,
            strides,
            n_conv_per_stage,
            conv_bias,
            norm_op,
            norm_op_kwargs,
            dropout_op,
            dropout_op_kwargs,
            nonlin,
            nonlin_kwargs,
            return_skips=True,
            nonlin_first=nonlin_first,
        )

        # NEW BLOCK! VSS3D
        bottleneck_channels = self.encoder.output_channels[-1]
        self.vss3d = VSS3DBottleneck(
            channels=bottleneck_channels,
            depth=1,             # replicate paper → 1 SS3D block
            d_state=16,
            drop_path_rate=0.05,
            attn_drop=0.0,
            mlp_drop=0.0,
            expansion_factor=1,
            use_checkpoint=False,
            orientation_order=None,
            add_post_layernorm=True,
            # mamba_layers=6       # replicate paper → 6 stacked Mamba layers inside SS3D
        )


        self.decoder = UNetDecoder(
            self.encoder, num_classes, n_conv_per_stage_decoder, deep_supervision, nonlin_first=nonlin_first
        )

    def forward(self, x):
        skips = self.encoder(x)
        print("[Debug] VSS3D is intact...")
        skips[-1] = self.vss3d(skips[-1])   # bottleneck refinement
        return self.decoder(skips)

    def compute_conv_feature_map_size(self, input_size):
        assert len(input_size) == convert_conv_op_to_dim(self.encoder.conv_op), (
            "just give the image size without color/feature channels or "
            "batch channel. Do not give input_size=(b, c, x, y(, z)). "
            "Give input_size=(x, y(, z))!"
        )
        return self.encoder.compute_conv_feature_map_size(input_size) + self.decoder.compute_conv_feature_map_size(
            input_size
        )

    @staticmethod
    def initialize(module):
        InitWeights_He(1e-2)(module)


class ResidualEncoderUNet(AbstractDynamicNetworkArchitectures):
    def __init__(
        self,
        input_channels: int,
        n_stages: int,
        features_per_stage: Union[int, List[int], Tuple[int, ...]],
        conv_op: Type[_ConvNd],
        kernel_sizes: Union[int, List[int], Tuple[int, ...]],
        strides: Union[int, List[int], Tuple[int, ...]],
        n_blocks_per_stage: Union[int, List[int], Tuple[int, ...]],
        num_classes: int,
        n_conv_per_stage_decoder: Union[int, Tuple[int, ...], List[int]],
        conv_bias: bool = False,
        norm_op: Union[None, Type[nn.Module]] = None,
        norm_op_kwargs: dict = None,
        dropout_op: Union[None, Type[_DropoutNd]] = None,
        dropout_op_kwargs: dict = None,
        nonlin: Union[None, Type[torch.nn.Module]] = None,
        nonlin_kwargs: dict = None,
        deep_supervision: bool = False,
        block: Union[Type[BasicBlockD], Type[BottleneckD]] = BasicBlockD,
        bottleneck_channels: Union[int, List[int], Tuple[int, ...]] = None,
        stem_channels: int = None,
    ):
        super().__init__()

        self.key_to_encoder = "encoder.stages"
        self.key_to_stem = "encoder.stem"
        self.keys_to_in_proj = ("encoder.stem.convs.0.conv", "encoder.stem.convs.0.all_modules.0")

        if isinstance(n_blocks_per_stage, int):
            n_blocks_per_stage = [n_blocks_per_stage] * n_stages
        if isinstance(n_conv_per_stage_decoder, int):
            n_conv_per_stage_decoder = [n_conv_per_stage_decoder] * (n_stages - 1)
        assert len(n_blocks_per_stage) == n_stages, (
            "n_blocks_per_stage must have as many entries as we have "
            f"resolution stages. here: {n_stages}. "
            f"n_blocks_per_stage: {n_blocks_per_stage}"
        )
        assert len(n_conv_per_stage_decoder) == (n_stages - 1), (
            "n_conv_per_stage_decoder must have one less entries "
            f"as we have resolution stages. here: {n_stages} "
            f"stages, so it should have {n_stages - 1} entries. "
            f"n_conv_per_stage_decoder: {n_conv_per_stage_decoder}"
        )
        # self.encoder = ResidualEncoder(
        #     input_channels,
        #     n_stages,
        #     features_per_stage,
        #     conv_op,
        #     kernel_sizes,
        #     strides,
        #     n_blocks_per_stage,
        #     conv_bias,
        #     norm_op,
        #     norm_op_kwargs,
        #     dropout_op,
        #     dropout_op_kwargs,
        #     nonlin,
        #     nonlin_kwargs,
        #     block,
        #     bottleneck_channels,
        #     return_skips=True,
        #     disable_default_stem=False,
        #     stem_channels=stem_channels,
        # )
        self.encoder = DCREncoder(
            input_channels,
            n_stages,                      # from plans
            features_per_stage,      # from plans
            conv_op,
            kernel_sizes,                  # from plans
            strides,                            # from plans (we’ll apply on Block-2)
            n_blocks_per_stage,      # from plans (keep it >= 2)
            conv_bias,
            norm_op, norm_op_kwargs,
            dropout_op, dropout_op_kwargs,
            nonlin, nonlin_kwargs,
            return_skips=True,
            disable_default_stem=False,                      # same behavior as ResidualEncoder
            stem_channels=None,                              # defaults to features_per_stage[0]
            pool_type="conv",
            stochastic_depth_p=getattr(self, "stochastic_depth_p", 0.0),
            squeeze_excitation=False                         # leave off for now
            # (Optional) knobs if you exposed them in DCRBlock:
            # dilation_xy=2, resnet_d_skip=True
        )

         # NEW BLOCK! VSS3D
        bottleneck_channels = self.encoder.output_channels[-1]
        self.vss3d = VSS3DBottleneck(
            channels=bottleneck_channels,
            depth=4,             # original paper uses 9, I will try to use 5
            d_state=16,
            drop_path_rate=0.05,
            attn_drop=0.0,
            mlp_drop=0.0,
            expansion_factor=1,
            use_checkpoint=False,
            orientation_order=None,
            add_post_layernorm=True,
            # mamba_layers=6       # replicate paper → 6 stacked Mamba layers inside SS3D
        )
        self.decoder = UNetDecoder(self.encoder, num_classes, n_conv_per_stage_decoder, deep_supervision)

    def forward(self, x):
        skips = self.encoder(x)
        # print("[Debug] VSS3D is intact in ResidualEncoderUNet...")
        skips[-1] = self.vss3d(skips[-1])   # bottleneck refinement
        return self.decoder(skips)

    def compute_conv_feature_map_size(self, input_size):
        assert len(input_size) == convert_conv_op_to_dim(self.encoder.conv_op), (
            "just give the image size without color/feature channels or "
            "batch channel. Do not give input_size=(b, c, x, y(, z)). "
            "Give input_size=(x, y(, z))!"
        )
        return self.encoder.compute_conv_feature_map_size(input_size) + self.decoder.compute_conv_feature_map_size(
            input_size
        )

    @staticmethod
    def initialize(module):
        InitWeights_He(1e-2)(module)
        init_last_bn_before_add_to_0(module)


class ResidualUNet(nn.Module):
    def __init__(
        self,
        input_channels: int,
        n_stages: int,
        features_per_stage: Union[int, List[int], Tuple[int, ...]],
        conv_op: Type[_ConvNd],
        kernel_sizes: Union[int, List[int], Tuple[int, ...]],
        strides: Union[int, List[int], Tuple[int, ...]],
        n_blocks_per_stage: Union[int, List[int], Tuple[int, ...]],
        num_classes: int,
        n_conv_per_stage_decoder: Union[int, Tuple[int, ...], List[int]],
        conv_bias: bool = False,
        norm_op: Union[None, Type[nn.Module]] = None,
        norm_op_kwargs: dict = None,
        dropout_op: Union[None, Type[_DropoutNd]] = None,
        dropout_op_kwargs: dict = None,
        nonlin: Union[None, Type[torch.nn.Module]] = None,
        nonlin_kwargs: dict = None,
        deep_supervision: bool = False,
        block: Union[Type[BasicBlockD], Type[BottleneckD]] = BasicBlockD,
        bottleneck_channels: Union[int, List[int], Tuple[int, ...]] = None,
        stem_channels: int = None,
        encoder_dilation_xy: int =1,                 # NEW
        encoder_force_dilation_stages: bool =False,   # NEW
    ):
        super().__init__()
        self.key_to_encoder = "encoder.stages"
        self.key_to_stem = "encoder.stem"
        self.keys_to_in_proj = ("encoder.stem.convs.0.conv", "encoder.stem.convs.0.all_modules.0")
        if isinstance(n_blocks_per_stage, int):
            n_blocks_per_stage = [n_blocks_per_stage] * n_stages
        if isinstance(n_conv_per_stage_decoder, int):
            n_conv_per_stage_decoder = [n_conv_per_stage_decoder] * (n_stages - 1)
        assert len(n_blocks_per_stage) == n_stages, (
            "n_blocks_per_stage must have as many entries as we have "
            f"resolution stages. here: {n_stages}. "
            f"n_blocks_per_stage: {n_blocks_per_stage}"
        )
        assert len(n_conv_per_stage_decoder) == (n_stages - 1), (
            "n_conv_per_stage_decoder must have one less entries "
            f"as we have resolution stages. here: {n_stages} "
            f"stages, so it should have {n_stages - 1} entries. "
            f"n_conv_per_stage_decoder: {n_conv_per_stage_decoder}"
        )
        # self.encoder = ResidualEncoder(
        #     input_channels,
        #     n_stages,
        #     features_per_stage,
        #     conv_op,
        #     kernel_sizes,
        #     strides,
        #     n_blocks_per_stage,
        #     conv_bias,
        #     norm_op,
        #     norm_op_kwargs,
        #     dropout_op,
        #     dropout_op_kwargs,
        #     nonlin,
        #     nonlin_kwargs,
        #     block,
        #     bottleneck_channels,
        #     return_skips=True,
        #     disable_default_stem=False,
        #     stem_channels=stem_channels,
        # )

        self.encoder = DCREncoder(
            input_channels,
            n_stages,                      # from plans
            features_per_stage,      # from plans
            conv_op,
            kernel_sizes,                  # from plans
            strides,                            # from plans (we’ll apply on Block-2)
            n_blocks_per_stage,      # from plans (keep it >= 2)
            conv_bias,
            norm_op, norm_op_kwargs,
            dropout_op, dropout_op_kwargs,
            nonlin, nonlin_kwargs,
            return_skips=True,
            disable_default_stem=False,                      # same behavior as ResidualEncoder
            stem_channels=None,                              # defaults to features_per_stage[0]
            pool_type="conv",
            stochastic_depth_p=getattr(self, "stochastic_depth_p", 0.0),
            squeeze_excitation=False,                         # leave off for now
            # (Optional) knobs if you exposed them in DCRBlock:
            dilation_xy=encoder_dilation_xy,
            force_dilation_stages=encoder_force_dilation_stages, 
        )

        bottleneck_channels = self.encoder.output_channels[-1]
        self.vss3d = VSS3DBottleneck(
            channels=bottleneck_channels,
            depth=3,             # howmany vss3d stacks, original paper uses 9, I will try to use 5
            d_state=16,
            drop_path_rate=0.05,
            attn_drop=0.0,
            mlp_drop=0.0,
            expansion_factor=1,
            use_checkpoint=False,
            orientation_order=None,
            add_post_layernorm=False,
            mamba_layers=1       # Control how many ssm(mamba) for each sequence
        )
        self.decoder = UNetResDecoder(self.encoder, num_classes, n_conv_per_stage_decoder, deep_supervision)

    def forward(self, x):
        skips = self.encoder(x)
        skips[-1] = self.vss3d(skips[-1])   # bottleneck refinement
        return self.decoder(skips)

    def compute_conv_feature_map_size(self, input_size):
        assert len(input_size) == convert_conv_op_to_dim(self.encoder.conv_op), (
            "just give the image size without color/feature channels or "
            "batch channel. Do not give input_size=(b, c, x, y(, z)). "
            "Give input_size=(x, y(, z))!"
        )
        return self.encoder.compute_conv_feature_map_size(input_size) + self.decoder.compute_conv_feature_map_size(
            input_size
        )

    @staticmethod
    def initialize(module):
        InitWeights_He(1e-2)(module)
        init_last_bn_before_add_to_0(module)


if __name__ == "__main__":
    data = torch.rand((1, 4, 128, 128, 128))

    model = PlainConvUNet(
        4,
        6,
        (32, 64, 125, 256, 320, 320),
        nn.Conv3d,
        3,
        (1, 2, 2, 2, 2, 2),
        (2, 2, 2, 2, 2, 2),
        4,
        (2, 2, 2, 2, 2),
        False,
        nn.BatchNorm3d,
        None,
        None,
        None,
        nn.ReLU,
        deep_supervision=True,
    )

    if False:
        import hiddenlayer as hl

        g = hl.build_graph(model, data, transforms=None)
        g.save("network_architecture.pdf")
        del g

    test_submodules_loadable(model)

    print(model.compute_conv_feature_map_size(data.shape[2:]))

    data = torch.rand((1, 4, 512, 512))

    model = PlainConvUNet(
        4,
        8,
        (32, 64, 125, 256, 512, 512, 512, 512),
        nn.Conv2d,
        3,
        (1, 2, 2, 2, 2, 2, 2, 2),
        (2, 2, 2, 2, 2, 2, 2, 2),
        4,
        (2, 2, 2, 2, 2, 2, 2),
        False,
        nn.BatchNorm2d,
        None,
        None,
        None,
        nn.ReLU,
        deep_supervision=True,
    )

    test_submodules_loadable(model)

    if False:
        import hiddenlayer as hl

        g = hl.build_graph(model, data, transforms=None)
        g.save("network_architecture.pdf")
        del g

    print(model.compute_conv_feature_map_size(data.shape[2:]))

    network = ResidualEncoderUNet(
        input_channels=32,
        n_stages=6,
        features_per_stage=[32, 64, 128, 256, 320, 320],
        conv_op=torch.nn.Conv3d,
        kernel_sizes=[[3, 3, 3] for _ in range(6)],
        strides=[[1, 1, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2]],
        n_blocks_per_stage=[1, 3, 4, 6, 6, 6],
        num_classes=2,
        n_conv_per_stage_decoder=[1, 1, 1, 1, 1],
        conv_bias=True,
        norm_op=torch.nn.InstanceNorm3d,
        norm_op_kwargs={"eps": 1e-5, "affine": True},
        nonlin=torch.nn.LeakyReLU,
        nonlin_kwargs={"inplace": True},
        deep_supervision=False,
    )
    network.initialize(network)
    test_submodules_loadable(network)
