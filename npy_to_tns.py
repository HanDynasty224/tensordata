# npy_to_tns_converter.py
import numpy as np
import os
from scipy import sparse
import time

def dense_to_tns(npy_file_path, tns_file_path=None, threshold=1e-10, start_index=1):
    """
    将稠密.npy张量转换为稀疏.tns格式
    
    参数:
        npy_file_path:r'D:\cuda\code\test1\sgd_test2_truedata\data\mat_to_npy\rtdata_webservice_matrix_rtt_f32.npy'
        tns_file_path: 输出的.tns文件路径（默认同名）
        threshold: 阈值，小于此值的视为零（默认1e-10）
        start_index: 坐标起始索引（默认1，MATLAB风格；设为0为C风格）
    """
    try:
        print(f"正在读取: {npy_file_path}")
        
        # 加载.npy文件
        tensor = np.load(npy_file_path)
        print(f"原始张量形状: {tensor.shape}, 数据类型: {tensor.dtype}")
        print(f"总元素数: {tensor.size:,}")
        
        # 查找非零元素
        if np.iscomplexobj(tensor):
            # 复数张量：计算模值
            mask = np.abs(tensor) > threshold
        else:
            # 实数张量：直接比较
            mask = np.abs(tensor) > threshold
        
        non_zero_indices = np.where(mask)
        non_zero_values = tensor[mask]
        
        n_nonzero = len(non_zero_values)
        print(f"非零元素数: {n_nonzero:,}")
        print(f"稀疏度: {n_nonzero/tensor.size*100:.4f}%")
        
        if n_nonzero == 0:
            print("警告: 没有找到非零元素！")
            return False
        
        # 设置输出文件名
        if tns_file_path is None:
            base_name = os.path.splitext(npy_file_path)[0]
            tns_file_path = f"{base_name}.tns"
        
        print(f"正在写入: {tns_file_path}")
        
        # 写入.tns文件
        with open(tns_file_path, 'w') as f:
            for i in range(n_nonzero):
                # 获取坐标（注意：numpy的where返回的是元组）
                coords = [dim[i] + start_index for dim in non_zero_indices]
                value = non_zero_values[i]
                
                # 写入坐标和值
                f.write(" ".join(map(str, coords)))
                f.write(f" {value}\n")
        
        # 计算文件大小
        file_size = os.path.getsize(tns_file_path)
        print(f"文件大小: {file_size/1024:.2f} KB" if file_size < 1024*1024 else 
              f"文件大小: {file_size/(1024*1024):.2f} MB")
        print(f"✅ 转换完成！")
        
        # 显示前几个元素作为示例
        print(f"\n前5个非零元素示例:")
        with open(tns_file_path, 'r') as f:
            for i, line in enumerate(f):
                if i < 5:
                    print(f"  {line.strip()}")
                else:
                    break
        
        return True
        
    except Exception as e:
        print(f"❌ 转换失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def sparse_to_tns(sparse_tensor, tns_file_path, start_index=1):
    """
    将scipy稀疏张量转换为.tns格式
    """
    if not sparse.issparse(sparse_tensor):
        raise ValueError("输入必须是scipy稀疏矩阵")
    
    # 转换为COO格式
    coo = sparse_tensor.tocoo()
    
    with open(tns_file_path, 'w') as f:
        for i, j, v in zip(coo.row, coo.col, coo.data):
            f.write(f"{i+start_index} {j+start_index} {v}\n")
    
    print(f"已保存: {tns_file_path}")
    return True

# 高级功能：带压缩的转换
def convert_with_compression(npy_file_path, compression_ratio=0.01, start_index=1):
    """
    通过保留最大的一部分元素来压缩张量
    """
    tensor = np.load(npy_file_path)
    
    # 获取绝对值最大的元素
    abs_values = np.abs(tensor).flatten()
    n_elements = tensor.size
    
    # 计算要保留的元素数量
    n_keep = int(n_elements * compression_ratio)
    n_keep = max(n_keep, 1000)  # 至少保留1000个元素
    
    # 找到阈值
    if n_keep >= n_elements:
        threshold = 0
    else:
        threshold = np.partition(abs_values, -n_keep)[-n_keep]
    
    print(f"保留前 {n_keep:,} 个最大元素 (压缩率: {compression_ratio*100:.1f}%)")
    print(f"阈值: {threshold:.6e}")
    
    return dense_to_tns(npy_file_path, threshold=threshold, start_index=start_index)

# 批量转换函数
def batch_convert_npy_to_tns(input_folder, output_folder=None, start_index=1):
    """
    批量转换文件夹中的所有.npy文件
    """
    import glob
    
    if output_folder is None:
        output_folder = input_folder
    
    os.makedirs(output_folder, exist_ok=True)
    
    npy_files = glob.glob(os.path.join(input_folder, "*.npy"))
    
    if not npy_files:
        print(f"在 {input_folder} 中没有找到.npy文件")
        return
    
    print(f"找到 {len(npy_files)} 个.npy文件")
    
    success_count = 0
    for npy_file in npy_files:
        print(f"\n{'='*50}")
        print(f"处理: {os.path.basename(npy_file)}")
        
        # 生成输出文件名
        base_name = os.path.splitext(os.path.basename(npy_file))[0]
        tns_file = os.path.join(output_folder, f"{base_name}.tns")
        
        if dense_to_tns(npy_file, tns_file, start_index=start_index):
            success_count += 1
    
    print(f"\n{'='*50}")
    print(f"批量转换完成！成功: {success_count}/{len(npy_files)}")

# 使用示例
if __name__ == "__main__":
    # 示例1: 基本转换
    npy_file = r'D:\cuda\code\test1\sgd_test2_truedata\data\mat_to_npy\rtdata_webservice_matrix_rtt_f32.npy' # 替换为你的.npy文件
    dense_to_tns(npy_file)
    
    # 示例2: 指定输出文件名和起始索引
    # dense_to_tns("tensor.npy", "output.tns", start_index=0)
    
    # 示例3: 批量转换
    # batch_convert_npy_to_tns("./npy_files", "./tns_files")
    
    # 示例4: 带压缩的转换
    # convert_with_compression("large_tensor.npy", compression_ratio=0.05)