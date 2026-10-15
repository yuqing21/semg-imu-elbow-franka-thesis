# 三台 WT9011DCL-BT50 运动与姿态同步记录器

这个 Python 程序使用电脑 Bluetooth Low Energy（BLE）同时连接 **3 台 WT9011DCL-BT50**，并发读取三轴加速度、三轴角速度和四元数，将三路数据记录到同一个 CSV 文件。

程序默认完成以下工作：

- 扫描名称包含 `WT` 的 BLE 设备；
- 选择三台 IMU，并依次编号为 `IMU1`、`IMU2`、`IMU3`；
- 先连接全部设备，再从同一个本机时间零点开始并发采集；
- 对每台设备周期发送运动与四元数寄存器读取指令；
- 实时显示加速度、角速度和 `Q0/Q1/Q2/Q3`；
- 自动把数据保存到 `data/three_imus_日期_时间.csv`；
- 在 CSV 中记录 IMU 编号、设备名称和设备地址，三路数据不会混淆。

四元数采用标量在前的顺序：

```text
Q0 = w
Q1 = x
Q2 = y
Q3 = z
```

## 1. 关于“同时记录”和时间同步

三台 IMU 全部连接成功后，程序才会创建共同的采集起点，并同时启动三个异步读取任务。CSV 中的 `elapsed_s` 都来自同一个电脑单调时钟，适合后续按时间对齐。

但 BLE 通信存在无线传输、操作系统调度和设备响应延迟。因此本程序实现的是**软件层并发记录**，并不是三台 IMU 内部 ADC/姿态算法的硬件触发同步。每一行时间表示电脑收到该组运动与姿态数据的时刻。

如果实验要求亚毫秒级硬件同步，需要支持外部触发或共享硬件时钟的传感器；仅靠这款 IMU 的普通 BLE 读取协议无法保证。

## 2. 使用条件

- Windows 11；
- 电脑自带支持 BLE 的蓝牙，或质量较好的 USB BLE 适配器；
- Python 3.10 或更高版本；
- 三台 WT9011DCL-BT50 均有足够电量。

产品资料称电脑蓝牙最多可连接 4 台，因此三台在产品设计范围内。不过实际稳定性仍与电脑蓝牙芯片、驱动和周围无线环境有关。

检查 Python：

```powershell
python --version
```

## 3. 准备三台 IMU

建议先在三台设备外壳上贴纸，标记为 A、B、C，避免实验时弄混。

1. 给三台 IMU 充电。
2. 分别短按按键开机。
3. 将三台设备放在电脑附近，首次测试建议距离小于 1 米。
4. 退出维特智能手机 APP、电脑上位机以及其他 BLE 工具。
5. 确认没有任何手机或其他电脑连接这三台 IMU。

BLE 外设通常同一时间只能被一个客户端占用。如果其中一台已经连接手机，电脑可能看得见它，却无法连接。

### 是否需要先在 Windows 设置里配对？

通常不需要。本程序直接扫描 BLE 广播并建立 GATT 连接。

如果连接反复失败，可以删除 Windows 中已有的旧配对记录，关闭再打开电脑蓝牙，然后重启三台 IMU。

## 4. 安装项目

打开 PowerShell：

```powershell
cd .\imu_quaternion_reader
```

如果 `.venv` 已存在并且已经安装依赖，可以直接进入下一节。首次使用时执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

不需要激活虚拟环境，后续直接使用 `.venv` 中的 Python 即可。

## 5. 第一次扫描：确认三台设备地址

三台 IMU 全部开机后执行：

```powershell
.\.venv\Scripts\python.exe app.py --list
```

可能看到：

```text
匹配设备：
  1. WT9011DCL-BT50  [地址-A]
  2. WT9011DCL-BT50  [地址-B]
  3. WT9011DCL-BT50  [地址-C]
```

名称可能完全相同，所以要用方括号中的设备地址区分。可以逐台开机扫描并记录地址与外壳贴纸 A/B/C 的对应关系。

如果扫描不到全部设备：

```powershell
.\.venv\Scripts\python.exe app.py --scan-timeout 20 --name-filter "" --list
```

## 6. 启动三台 IMU 记录

最简单的启动方式：

```powershell
.\.venv\Scripts\python.exe app.py
```

程序默认需要三台设备：

- 如果恰好扫描到三台候选 IMU，会自动全部选择；
- 如果扫描到三台以上，会要求输入三个序号；
- 输入顺序就是 `IMU1`、`IMU2`、`IMU3` 的顺序。

例如输入：

```text
1,3,2
```

表示列表中的设备 1 是 `IMU1`，设备 3 是 `IMU2`，设备 2 是 `IMU3`。

三台全部连接成功后才开始记录。终端输出类似：

```text
       时间      设备       加速度(m/s²)       角速度(°/s)       四元数(w,x,y,z)
14:32:10.125 [IMU1] A=(+0.012,-0.031,+9.801) m/s²  G=(+0.10,-0.20,+0.05) °/s  Q=(+0.99832,-0.01245,+0.02512,+0.04895)
```

按 `Ctrl+C` 停止。程序会关闭 CSV 并断开全部设备。

安装完成后也可以双击 `run.bat`，它会启动默认的三台模式。

## 7. 固定三台设备及编号

如果附近有其他维特设备，建议明确指定三个地址。`--address` 要重复三次，出现顺序对应 `IMU1/2/3`：

```powershell
.\.venv\Scripts\python.exe app.py `
  --address "设备A地址" `
  --address "设备B地址" `
  --address "设备C地址"
```

建议把这条命令保存到实验笔记中，以后每次运行都能保持相同编号。

## 8. CSV 文件

默认输出位置：

```text
data\three_imus_YYYYMMDD_HHMMSS.csv
```

指定文件名：

```powershell
.\.venv\Scripts\python.exe app.py --csv data\experiment_01.csv
```

只显示、不保存：

```powershell
.\.venv\Scripts\python.exe app.py --no-csv
```

CSV 字段：

| 字段 | 含义 |
|---|---|
| `time_iso` | 带本地时区的电脑接收时间 |
| `elapsed_s` | 三台共同开始记录后的经过时间，单位秒 |
| `imu_id` | `IMU1`、`IMU2` 或 `IMU3` |
| `device_name` | BLE 设备名称 |
| `device_address` | 用于唯一识别设备的地址/Windows 设备 ID |
| `acc_x_m_s2`、`acc_y_m_s2`、`acc_z_m_s2` | 设备坐标系三轴加速度，单位 m/s²，包含重力分量 |
| `gyro_x_deg_s`、`gyro_y_deg_s`、`gyro_z_deg_s` | 设备坐标系三轴角速度，单位 °/s |
| `q0_w` | 标量分量 Q0/w |
| `q1_x` | Q1/x |
| `q2_y` | Q2/y |
| `q3_z` | Q3/z |
| `norm` | 四元数模长 |

同一时刻附近的三条记录分别属于三台 IMU。分析时可以按 `imu_id` 分组，再根据 `elapsed_s` 插值或匹配最近时间点。

程序默认对四元数单位化，所以 `norm` 通常接近 `1.0`。保存未经单位化的换算值：

```powershell
.\.venv\Scripts\python.exe app.py --no-normalize
```

## 9. 读取频率

默认每台约 10 Hz：

```powershell
.\.venv\Scripts\python.exe app.py --interval 0.1
```

约 20 Hz：

```powershell
.\.venv\Scripts\python.exe app.py --interval 0.05
```

三台同时通信时，过高请求频率可能导致延迟或丢包。建议先使用默认 10 Hz，确认稳定后再提高。

这里设置的是电脑发送寄存器读取请求的间隔，不等于严格的硬件采样频率。

## 10. 校准建议

正式采集前，分别使用维特智能官方上位机或手机 APP 校准每一台 IMU：

1. 每次只连接和校准一台；
2. 加速度校准时稳定、水平放置；
3. 使用 9 轴算法时执行磁场校准；
4. 磁场校准时绕三个轴分别缓慢旋转；
5. 在实际实验地点校准；
6. 远离磁铁、扬声器、大电流电缆和铁磁性结构；
7. 保存设置并退出官方软件；
8. 三台均校准完成后，再启动本程序。

## 11. 常见问题

### 只能找到一台或两台

- 确认三台都已开机且有电；
- 关闭手机 APP 和官方上位机；
- 逐台重启 IMU；
- 扫描时间改为 20 秒；
- 用 `--name-filter "" --list` 查看所有附近设备；
- 将三台设备放到电脑附近。

### 三台都能找到，但连接到第二台或第三台时失败

- 电脑蓝牙芯片或驱动可能无法稳定维持三路连接；
- 确认没有其他应用占用设备；
- 更新电脑蓝牙驱动；
- 改用质量较好的 USB BLE 适配器；
- 重启电脑蓝牙和全部 IMU；
- 先用官方工具逐台确认每台均可单独连接。

### 三台编号每次不一样

扫描列表顺序不代表物理位置。先记录设备地址，再使用三个 `--address` 固定顺序。

### 某一台连接中途断开

为了避免生成表面正常但实际缺少一路的实验数据，只要任意一台断开，程序就停止本轮记录、关闭 CSV，并断开其余设备。排除问题后重新开始一次完整实验。

### 连接成功但没有完整数据

程序会向每台设备周期发送两条只读指令：

```text
FF AA 27 34 00
FF AA 27 51 00
```

目标设备应分别返回运动寄存器和四元数寄存器的 20 字节数据。可打开原始数据输出：

```powershell
.\.venv\Scripts\python.exe app.py --raw
```

### 数据延迟或丢失

- 使用默认 `--interval 0.1`；
- 缩短设备与电脑的距离；
- 远离 2.4 GHz 干扰源；
- 使用更好的蓝牙适配器；
- 不要同时运行官方上位机；
- 避免在记录期间启动新的蓝牙扫描。

### PowerShell 阻止 Activate.ps1

本说明中的命令直接调用 `.venv\Scripts\python.exe`，不需要运行激活脚本，也不需要更改执行策略。

## 12. 其他参数

临时改成连接两台进行排错：

```powershell
.\.venv\Scripts\python.exe app.py --count 2
```

查看完整帮助：

```powershell
.\.venv\Scripts\python.exe app.py --help
```

## 13. 运行协议测试

测试不需要连接真实 IMU：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 14. 协议和实现依据

- 产品资料：[WT9011DCL-BT50 产品资料](https://wit-motion.yuque.com/wumwnr/docs/eeb0ridm0cnakfyn?singleDoc)
- 通讯协议：[蓝牙 5.0 通讯协议](https://wit-motion.yuque.com/wumwnr/docs/ycui87fgg1mepk1u)
- 官方示例：[WITMOTION/WitBluetooth_BWT901BLE5_0](https://github.com/WITMOTION/WitBluetooth_BWT901BLE5_0)
- Bleak 文档：[Bleak Bluetooth Low Energy client](https://bleak.readthedocs.io/)

程序只读取寄存器，不会向 IMU 写入校准、算法或永久配置。
