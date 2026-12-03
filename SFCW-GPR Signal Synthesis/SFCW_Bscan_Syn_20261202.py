import numpy as np
import time
import matplotlib.pyplot as plt
import h5py
from scipy import signal
import cupy as cp
from scipy.signal import butter, filtfilt, firwin, lfilter, hilbert, hamming, windows
from cupyx.scipy.fft import fft, ifft, fftfreq



def h5extract(filepath, is_bscan):
    """
    H5EXTRACT Extract data from HDF5 file
    """
    dir_name = 'Ez'  # Default dataset name

    if is_bscan:
        # Extract B-scan data (single receiver)
        datapath = f'/rxs/rx1/{dir_name}'
        with h5py.File(filepath, 'r') as f:
            data = f[datapath][:]
            # Get file attributes
            info = dict(f.attrs)
            tt = np.arange(0, len(data)) * info['dt']
            # print(info['dt'])
    else:
        # Extract data from all receivers
        datapath = f'/rxs/rx1/{dir_name}'

        with h5py.File(filepath, 'r') as f:
            # Get number of receivers (NRX)
            rx_group = f['/rxs']
            NRX = len(rx_group.keys())

            # Get data length from the first receiver
            len_data = len(f[datapath])

            # Initialize data matrix
            data = np.zeros((len_data, NRX))

            # Get file attributes
            info = dict(f.attrs)

            # Read data from each receiver
            for i in range(1, NRX + 1):
                datapath_i = f'/rxs/rx{i}/{dir_name}'
                data[:, i - 1] = f[datapath_i][:]

    return info, data, tt


def contsine(fs, fn, td, k):
    """
    输出一个适用于gprMax仿真的固定频率余弦信号

    Parameters:
        fs: 采样频率
        fn: 信号频率
        td: 信号持续时间
        k: 斜率系数

    Returns:
        t: 时间向量
        output_I: 同相分量 (I)
        output_Q: 正交分量 (Q)
    """
    dt = 1 / fs
    t = cp.arange(0, td, dt)  # 使用CuPy
    # hn = 2 * cp.pi * fn * t

    # 计算幅度包络
    An = k * fn * t
    # 将大于1的值限制为1
    An[An >= 1] = 1

    # 生成同相和正交分量

    output_I = An * cp.sin(2 * cp.pi * fn * t)
    output_Q = An * cp.cos(2 * cp.pi * fn * t)


    return t, output_I, output_Q


def ricker_wave(fs, freq, td):
    dt = 1 / fs
    t = cp.arange(0, td, dt)  # 使用CuPy
    chi = cp.sqrt(2) / freq
    delay = t - chi
    zeta = (cp.pi) ** 2 * freq ** 2
    normalise = 1 / (2 * zeta)
    Pulse = -(2 * zeta * (2 * zeta * delay**2 - 1) * cp.exp(-zeta * delay**2)) * normalise
    return t, Pulse


def square_wave(fs, freq, td):
    dt = 1 / fs
    t = cp.arange(0, td, dt)  # 使用CuPy
    amplitude = freq
    phase = 2 * cp.pi * freq * t  # 相位随时间变化
    square_wave_I = cp.sign(cp.sin(phase))  # 生成 ±1 的方波
    square_wave_Q = cp.sign(cp.cos(phase))  # 生成 ±1 的方波

    output_I = (square_wave_I + 1) / 2 * amplitude  # 转换为 0~amplitude 的方波（占空比 50%）
    output_Q = (square_wave_Q + 1) / 2 * amplitude

    return t, output_I, output_Q

def impulse(fs, td):
    dt = 1 / fs
    t = cp.arange(0, td, dt)  # 使用CuPy

    impulse = cp.where((t == 0) | (t < dt), 1, 0)

    return t, impulse



def mixer(input_arg1, input_arg2):
    """
    MIXER 信号混频器

    对两个输入信号进行逐元素相乘（混频）

    Parameters:
        input_arg1: 第一个输入信号（数组或标量）
        input_arg2: 第二个输入信号（数组或标量）

    Returns:
        output: 混频后的输出信号
    """
    output = input_arg1 * input_arg2
    return output



def butter_filter(signal, n, Wn, fs=None, btype='low'):
    """
    等效于MATLAB的butter函数

    参数:
    n: 滤波器阶数
    Wn: 截止频率(Hz)或归一化频率
    fs: 采样频率(可选)
    btype: 滤波器类型 'low', 'high', 'band'
    """
    if fs is not None:
        # 如果提供了采样频率，计算归一化频率
        nyquist = 0.5 * fs
        normal_cutoff = Wn / nyquist
    else:
        # 如果Wn已经是归一化频率
        normal_cutoff = Wn

    b, a = butter(n, normal_cutoff, btype=btype, analog=False)
    signal = cp.asnumpy(signal)
    filtered_signal = filtfilt(b, a, signal)
    filtered_signal = cp.asarray(filtered_signal)
    return filtered_signal




def IQ_SF(I, Q):
    """
    等效于MATLAB的 SF(k) = mean(I(round(length(I)/2), k)) + 1j*mean(Q(round(length(Q)/2), k))

    参数:
    I: 同相分量矩阵 (2D array)
    Q: 正交分量矩阵 (2D array)
    k: 列索引

    返回:
    SF_k: 复数信号值
    """
    # 计算中间行索引 (等效于 round(length(I)/2))
    mid_row_I = round(I.shape[0] / 2)
    mid_row_Q = round(Q.shape[0] / 2)

    # 提取指定列的数据并计算平均值
    # real_part = cp.mean(I[mid_row_I])
    # imag_part = cp.mean(Q[mid_row_Q])

    # real_part = I[mid_row_I]
    # imag_part = Q[mid_row_Q]

    real_part = cp.mean(I)
    imag_part = cp.mean(Q)

    # 形成复数
    SF_k = real_part + 1j * imag_part

    return SF_k




def frequency_domain_filter(FFTSize, StartFreq, StopFreq, Df, freqs, SF, NumberPulses):
    """
    # FFTSize         : 总的 FFT 点数
    # StartFreq      : 起始频率（Hz）
    # StopFreq       : 终止频率（Hz）
    # Df             : 频率步长（Hz）
    # freqs          : 一个长度为 NumberPulses 的频率数组（Hz）
    # SF             : 每个频率点对应的复数信号值
    # NumberPulses   : 频率点数量（= len(freqs)）
    """

    freqs = cp.asnumpy(freqs)

    # 初始化频域向量
    WW = np.zeros(FFTSize, dtype=complex)

    # 频率延迟因子
    SF_Delay = np.exp(-1j * 2 * np.pi * freqs * 1e-9)  # 注意单位

    # 起止索引（Python 从0开始）
    start_idx = int(round(StartFreq / Df))
    stop_idx = int(round(StopFreq / Df))

    # print(start_idx, stop_idx)

    # 构造 Hamming 窗, 用于平滑
    hamming_window = windows.hamming(NumberPulses)

    # print(SF.shape)
    # 频域正频部分赋值
    WW[start_idx: stop_idx + 1] = SF_Delay * SF * hamming_window

    # # 构造矩形窗
    # rect_window = windows.boxcar(NumberPulses)
    # 频域正频部分赋值
    # WW[start_idx: stop_idx + 1] = SF_Delay * SF * rect_window


    # 构造负频部分（共轭对称）
    WW[FFTSize - stop_idx: FFTSize - start_idx + 1] = np.conj(WW[start_idx: stop_idx + 1][::-1])
    # WW[FFTSize - stop_idx: FFTSize - start_idx + 1] = np.conj(WW[start_idx: stop_idx + 1])

    # IFFT，乘以 FFTSize 做归一化
    SFCWPulse = FFTSize * np.real(np.fft.ifft(WW))

    return WW, SFCWPulse





def SFCW_Bscan_main_Show(impulse_out_path, ricker_out_path, FFTSize, StartFreq, StopFreq, Df, ts):

    T_max = 1 / Df

    # Extract HDF5 simulation data
    info1, data1, t1 = h5extract(impulse_out_path, True)

    info2, data2, t2 = h5extract(ricker_out_path, True)

    dt = ts / data1.shape[0]
    fs = 1 / dt

    NumberPulses = int((StopFreq - StartFreq) / Df) + 1

    # 将数据转移到GPU
    data_gpu = cp.asarray(data1)
    M = data_gpu.shape[0]

    Syn_Ascan = cp.zeros((M, NumberPulses))
    Mixer_I = cp.zeros((M, NumberPulses))
    Mixer_Q = cp.zeros((M, NumberPulses))

    Syn_Ascan_I = cp.zeros((M, NumberPulses))
    Syn_Ascan_Q = cp.zeros((M, NumberPulses))
    IQ_res = cp.zeros(NumberPulses, dtype=cp.complex128)

    Bscan_WW = np.zeros((int(FFTSize / (T_max / ts)), data_gpu.shape[1]), dtype=cp.complex128)
    Bscan_SFCWPulse = np.zeros((int(FFTSize / (T_max / ts)), data_gpu.shape[1]))
    freqs = cp.zeros(NumberPulses)
    strat_time = time.time()
    for i in range(data_gpu.shape[1]):
        ht = data_gpu[:, i]
        for k in range(NumberPulses):
            freq = StartFreq + k * Df
            freqs[k] = freq
            t, Tx_I, Tx_Q = contsine(fs, freq, ts, 0.25)

            # 信号卷积
            Ascan = cp.convolve(ht, Tx_I, mode='full')
            Syn_Ascan[:, k] = Ascan[:len(ht)]
            # 信号混合
            Mixer_I[:, k] = mixer(Syn_Ascan[:, k], Tx_I)
            Mixer_Q[:, k] = mixer(Syn_Ascan[:, k], Tx_Q)

            # 信号滤波
            Syn_Ascan_I[:, k] = butter_filter(Mixer_I[:, k], 2, freq * 2 / fs)
            Syn_Ascan_Q[:, k] = butter_filter(Mixer_Q[:, k], 2, freq * 2 / fs)
            IQ_res[k] = IQ_SF(Syn_Ascan_I[:, k], Syn_Ascan_Q[:, k])

        IQ_res = cp.asnumpy(IQ_res)
        WW, SFCWPulse = frequency_domain_filter(FFTSize, StartFreq, StopFreq, Df, freqs, IQ_res, NumberPulses)
        WW_New = WW[: int(FFTSize / (T_max / ts))]
        SFCWPulse_New = SFCWPulse[: int(FFTSize / (T_max / ts))]
        Bscan_WW[:, i] = WW_New
        Bscan_SFCWPulse[:, i] = SFCWPulse_New

        print(f'{i + 1}/{data_gpu.shape[1]}')

    end_time = time.time()
    print(f'Time taken: {end_time - strat_time:.4f} seconds')
    fig = plt.figure(figsize=(8, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(data2, aspect='auto', cmap='gray')
    plt.title('1600 MHz SFIP-GPR')
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude')

    plt.subplot(1, 2, 2)
    plt.imshow(Bscan_SFCWPulse, aspect='auto', cmap='gray')
    plt.title('200-1600 MHz SFCW-GPR')
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude')
    plt.tight_layout()
    # plt.show()
    fig.savefig('Bscan_SFCWP.png', dpi=600, bbox_inches='tight')


if __name__ == '__main__':
    # Main code
    impulse_out_path = r'./impulse_merged.out'
    ricker_out_path = r'./ricker_1600MHz_merged.out'
    FFTSize = 2000
    StartFreq = 200e6
    StopFreq = 1600e6
    Df = 5e6
    ts = 50e-9
    id = 0
    SFCW_Bscan_main_Show(impulse_out_path, ricker_out_path, FFTSize, StartFreq, StopFreq, Df, ts)


