# TSMC65N 原生适配

[English](tsmc65n.md) | [中文说明](tsmc65n_zh.md)

`tsmc65n` binding 在 CircuitOpt 内部直接求值用户本地已有许可的 TSMC 65 nm
low-power 模型。默认的 `tsmc65n.nmos` / `tsmc65n.pmos` 不会启动 ngspice：
CircuitOpt 解析 HSPICE library，展开选中的 macro/bin，并把得到的 BSIM4.5 模型交给
随包的原生 compact-model 后端。

## 本地模型文件

模型文件只作为本地输入，不应提交到 Git。项目内推荐布局为：

```text
PDK/tsmc65n/models/online/2.5V/hspice/crn65lp_2d5_lk_v1d7.l
PDK/tsmc65n/models/online/3.3V/hspice/crn65lp_3d3_lk_v1d5.l
```

解析顺序为：

1. `TSMC65_MODEL_DIR`
2. `TSMC65_PDK_ROOT`
3. 项目内 `PDK/tsmc65n`
4. `PDK_ROOT/tsmc65n`

## JSON 绑定

```json
{
  "models": {
    "MN": {"pdk": "tsmc65n", "model": "nmos",
           "section": "inherit", "bin": "auto", "voltage": "2.5V"},
    "MP": {"pdk": "tsmc65n", "model": "pmos",
           "section": "inherit", "bin": "auto", "voltage": "2.5V", "vb": 2.5}
  }
}
```

`voltage` 选择 2.5 V 或 3.3 V 模型族。几何单位为微米。支持的工艺角为
`tt`、`ss`、`ff`、`sf`、`fs`；`nom` 等价于 `tt`。

### 阈值与氧化层型号

`model` 不止接受极性。从 Cadence 网表导入的电路会写明设计实际使用的
foundry 模型名，该名字会被如实沿用：

```json
{"pdk": "tsmc65n", "model": "nch_hvt",
 "section": "inherit", "bin": "auto", "voltage": "2.5V"}
```

| `model` | 器件 |
| --- | --- |
| `nmos` / `pmos` | 标准 Vt 核心管（`nch_mac` / `pch_mac`） |
| `nch_hvt` / `pch_hvt` | 高 Vt 核心管 |
| `nch_lvt` / `pch_lvt` | 低 Vt 核心管 |
| `nch_mlvt` / `pch_mlvt` | 中低 Vt 核心管 |
| `nch_18`、`nch_25`、`nch_33`（及 `pch_`） | 1.8 V / 2.5 V / 3.3 V I/O 管 |
| `nch_25od33`、`nch_25ud18`（及 `pch_`） | 过驱/欠驱 I/O 管 |

每个名字同时接受 `_mac` 写法（`nch_hvt_mac`），两者解析到同一个宏子电路——
即 TSMC 支持用于电路仿真的封装。需要注意由此带来的后果：网表中写作裸模型卡
`nch_hvt` 的器件，在这里是通过 `nch_hvt_mac` 仿真的，这符合 foundry 的使用
意图，但与 Spectre 直接实例化裸卡并非逐位一致。

I/O 型号需要 I/O 几何。`nch_25` 没有 60 nm 的 bin，因此请求 60 nm 会以
`selects 0 bins` 报错，而不会悄悄退回到核心管；请使用该型号真正分 bin 的沟长
（2.5 V 为 0.28 µm 及以上）。

可用下面命令跑最小示例：

```bash
circuit-opt run examples/tsmc65n_inverter.json --analysis transient
```

## 范围

该适配用于本地仿真与优化实验，不替代官方 TSMC 流程、原理图/版图库、可靠性或统计
sign-off、寄生提取、DRC、LVS 或 foundry 批准的 tapeout 检查。
