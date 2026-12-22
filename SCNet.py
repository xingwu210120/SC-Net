import sys
import torch
from torch import nn
import torch.nn.functional as F
from torch import Tensor
from Net.prepart.basicpart1 import *
from Net.prepart.pre import *

class RNsteam(nn.Module):
    def __init__(self):
        super(RNsteam, self).__init__()
        self.pre1 = HPF()
        self.gct1 = GCT(30, mode='l2')
        self.Pre_conv_1 = ConvBn(30, 64, 1, 1, 0, bias=False)

        self.TLU = nn.Hardtanh(-3, 3)
        self.gct2 = GCT(64, mode='l2')
        self.conv_1 = ConvBn(64, 32, 1, 1, 0, bias=False)

    def forward(self, inputs):
        out = self.pre1(inputs)
        out = self.gct1(out)
        out = self.Pre_conv_1(out)
        out = self.TLU(out)
        out = self.gct2(out)
        out = self.conv_1(out)
        return out

class ICsteam(nn.Module):
    def __init__(self):
        super(ICsteam, self).__init__()
        self.b1_1 = Block1(1, 64)
        self.b1_2 = Block1(64, 16)

        self.b2_1 = Block2(16, 16)
        self.b2_2 = Block2(16, 16)
        self.b2_3 = Block2(16, 16)

    def forward(self, inputs):
        x = self.b1_1(inputs)
        x = self.b1_2(x)
        x = self.b2_1(x)
        x = self.b2_2(x)
        output = self.b2_3(x)
        return output

class GatedFusion(nn.Module):
    def __init__(self, in_channels1, in_channels2, in_channels3, out_channels):
        super(GatedFusion, self).__init__()
        total_in = in_channels1 + in_channels2 + in_channels3
        self.out_conv = nn.Conv2d(total_in, out_channels, kernel_size=3, padding=1)
        self.se = SEBlock(out_channels)

    def forward(self, x1, x2, x3):
        x = torch.cat([x1, x2, x3], dim=1)
        out = self.out_conv(x)
        out = self.se(out)
        return out

class Prefusion(nn.Module):
    def __init__(self, outchannels=32):
        super(Prefusion, self).__init__()
        self.ICsteam = ICsteam()
        self.RNsteam = RNsteam()
        self.presam = pre_layer()
        self.fusion = Fusion(16)

        self.gate = GatedFusion(48, 32, 30, outchannels)

    def forward(self, inputs):
        x_IC = self.ICsteam(inputs)
        out_IC = self.fusion(x_IC)
        out_IC = F.interpolate(out_IC, size=(256, 256),mode='bilinear', align_corners=False)
        x_RN = self.RNsteam(inputs)
        x_pre = self.presam(inputs)
        out = self.gate(out_IC, x_RN, x_pre)
        return out

class FFT_Style_Pool(nn.Module):
    def __init__(self, return_log=True, eps=1e-8):
        super(FFT_Style_Pool, self).__init__()
        self.return_log = return_log
        self.eps = eps

    def forward(self, x):
        N, C, _, _ = x.size()
        fft = torch.fft.fft2(x, norm='ortho')
        magnitude = torch.sqrt(fft.real ** 2 + fft.imag ** 2 + self.eps)
        if self.return_log:
            magnitude = torch.log1p(magnitude)

        mag_flat = magnitude.view(N, C, -1)
        mean = mag_flat.mean(dim=2, keepdim=True)
        std = mag_flat.std(dim=2, keepdim=True)
        return torch.cat([mean, std], dim=1)

class SEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SEBlock, self).__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channel, channel // reduction, 1),
            nn.ReLU(),
            nn.Conv2d(channel // reduction, channel, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        weight = self.fc(x)
        return x * weight

class CollaborativeTransformers(nn.Module):
    def __init__(self):
        super(CollaborativeTransformers, self).__init__()
        self.cafm = CLTF(128)
        self.mult = MSDWConv(128, 2, True)

    def forward(self, x):
        temp = x
        out = self.cafm(x)
        out = temp + out
        out1 = self.mult(out)
        out = out + out1
        return out

class SCNet(nn.Module):
    def __init__(self):
        super(SCNet, self).__init__()

        self.pre = Prefusion()

        self.downSample1 = nn.Sequential(
            SConvblock(32),
            SConvblock(32),
            ConAvg(32, 64)
        )
        self.downSample2 = nn.Sequential(
            SConvblock(64),
            SConvblock(64),
            ConAvg(64, 128)
        )
        self.downSample3 = nn.Sequential(
            SConvblock(128),
            SConvblock(128),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(3, 2, 1)
        )
        self.att = CollaborativeTransformers()

        self.StylePool = FFT_Style_Pool()
        self.fc = nn.Linear(256, 2)

    def forward(self, input):
        out = self.pre(input)

        out = self.downSample1(out)
        out = self.downSample2(out)
        out = self.downSample3(out)

        out = self.att(out)
        print(out.shape)
        out = self.StylePool(out)
        out = out.view(out.size(0), -1)

        output = self.fc(out)
        return output

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == "__main__":
    import torch
    from thop import profile, clever_format

    device = torch.device("cpu")
    x = torch.randn(1, 1, 256, 256).to(device)

    net = SCNet().to(device)
    net.eval()

    saved_inputs = {}

    def make_hook(name):
        def hook(m, inputs, output):

            saved_inputs[name] = inputs
        return hook

    h_ic = net.pre.ICsteam.register_forward_hook(make_hook("pre.ICsteam"))
    h_rn = net.pre.RNsteam.register_forward_hook(make_hook("pre.RNsteam"))
    h_pre = net.pre.presam.register_forward_hook(make_hook("pre.presam"))
    h_fusion = net.pre.fusion.register_forward_hook(make_hook("pre.fusion"))
    h_gate = net.pre.gate.register_forward_hook(make_hook("pre.gate"))

    h_ds1 = net.downSample1.register_forward_hook(make_hook("downSample1"))
    h_ds2 = net.downSample2.register_forward_hook(make_hook("downSample2"))
    h_ds3 = net.downSample3.register_forward_hook(make_hook("downSample3"))
    h_att = net.att.register_forward_hook(make_hook("att"))
    h_pool = net.StylePool.register_forward_hook(make_hook("StylePool"))

    with torch.no_grad():
        out = net(x)
    print("Test forward OK, output shape:", out.shape)

    module_stats = []

    with torch.no_grad():
        pre_flops, pre_params = profile(net.pre, inputs=(x,), verbose=False)
    module_stats.append(("Prefusion (whole)", pre_params, pre_flops))

    sub_stats = []

    ic_in = saved_inputs["pre.ICsteam"]
    ic_flops, ic_params = profile(net.pre.ICsteam, inputs=ic_in, verbose=False)
    sub_stats.append(("  ├─ ICsteam", ic_params, ic_flops))

    rn_in = saved_inputs["pre.RNsteam"]
    rn_flops, rn_params = profile(net.pre.RNsteam, inputs=rn_in, verbose=False)
    sub_stats.append(("  ├─ RNsteam", rn_params, rn_flops))

    presam_in = saved_inputs["pre.presam"]
    presam_flops, presam_params = profile(net.pre.presam, inputs=presam_in, verbose=False)
    sub_stats.append(("  ├─ pre_layer", presam_params, presam_flops))

    fusion_in = saved_inputs["pre.fusion"]
    fusion_flops, fusion_params = profile(net.pre.fusion, inputs=fusion_in, verbose=False)
    sub_stats.append(("  ├─ Fusion", fusion_params, fusion_flops))

    gate_in = saved_inputs["pre.gate"]
    gate_flops, gate_params = profile(net.pre.gate, inputs=gate_in, verbose=False)
    sub_stats.append(("  └─ GatedFusion", gate_params, gate_flops))

    ds1_in = saved_inputs["downSample1"]
    ds1_flops, ds1_params = profile(net.downSample1, inputs=ds1_in, verbose=False)
    module_stats.append(("downSample1", ds1_params, ds1_flops))

    ds2_in = saved_inputs["downSample2"]
    ds2_flops, ds2_params = profile(net.downSample2, inputs=ds2_in, verbose=False)
    module_stats.append(("downSample2", ds2_params, ds2_flops))

    ds3_in = saved_inputs["downSample3"]
    ds3_flops, ds3_params = profile(net.downSample3, inputs=ds3_in, verbose=False)
    module_stats.append(("downSample3", ds3_params, ds3_flops))

    att_in = saved_inputs["att"]
    att_flops, att_params = profile(net.att, inputs=att_in, verbose=False)
    module_stats.append(("CollaborativeTransformer", att_params, att_flops))

    style_in = saved_inputs["StylePool"]
    try:
        pool_flops, pool_params = profile(net.StylePool, inputs=style_in, verbose=False)
    except Exception:
        pool_flops, pool_params = 0, sum(p.numel() for p in net.StylePool.parameters())
    module_stats.append(("FFT_Style_Pool", pool_params, pool_flops))

    with torch.no_grad():
        pool_out = net.StylePool(style_in[0])
        fc_in = pool_out.view(pool_out.size(0), -1)
    fc_flops, fc_params = profile(net.fc, inputs=(fc_in,), verbose=False)
    module_stats.append(("Classifier (fc)", fc_params, fc_flops))

    total_flops, total_params = profile(net, inputs=(x,), verbose=False)

    print("\n================== Module-level complexity ==================")
    print("{:<40} {:>12} {:>14}".format("Module", "Params", "FLOPs"))
    print("-" * 70)
    for name, params, flops in module_stats:
        p_str, f_str = clever_format([params, flops], "%.3f")
        print("{:<40} {:>12} {:>14}".format(name, p_str, f_str))
    print("-" * 70)
    tp_str, tf_str = clever_format([total_params, total_flops], "%.3f")
    print("{:<40} {:>12} {:>14}".format("TOTAL (WLNet)", tp_str, tf_str))

    print("\n------ Prefusion inner breakdown ------")
    for name, params, flops in sub_stats:
        p_str, f_str = clever_format([params, flops], "%.3f")
        print("{:<40} {:>12} {:>14}".format(name, p_str, f_str))

    print("\nShare of FLOPs (w.r.t whole WLNet):")
    for name, params, flops in module_stats:
        share = (flops / total_flops * 100) if total_flops > 0 else 0.0
        print("{:<40} {:6.2f}%".format(name, share))

    h_ic.remove()
    h_rn.remove()
    h_pre.remove()
    h_fusion.remove()
    h_gate.remove()
    h_ds1.remove()
    h_ds2.remove()
    h_ds3.remove()
    h_att.remove()
    h_pool.remove()
