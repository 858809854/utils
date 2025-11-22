import os
import pickle
import shutil
from PIL import Image
from torchvision.datasets import CIFAR100

def load_cifar100_meta(meta_file_path):
    """手动解析CIFAR-100的meta文件（兼容Python 3.x）"""
    with open(meta_file_path, 'rb') as f:
        # Py3.10解析Python 2.x生成的pickle文件，需指定encoding='latin1'
        meta_data = pickle.load(f, encoding='latin1')
    # CIFAR-100官方meta文件中固定包含'fine_label_names'字段
    return meta_data['fine_label_names']

def convert_cifar100(target_base):
    # 1. 路径配置（使用绝对路径更稳定，避免相对路径歧义）
    temp_source_dir = os.path.abspath("temp_cifar100_download")  # 临时下载目录
    target_cifar_dir = os.path.join(os.path.abspath(target_base), "cifar100_images")
    train_save_dir = os.path.join(target_cifar_dir, "train")
    val_save_dir = os.path.join(target_cifar_dir, "val")

    # 创建目录（exist_ok=True避免重复创建报错）
    for dir_path in [train_save_dir, val_save_dir, temp_source_dir]:
        os.makedirs(dir_path, exist_ok=True)
    print(f"目标目录创建完成: {target_cifar_dir}")

    # 2. 下载并加载数据集（Torch 2.x的CIFAR100接口兼容）
    # 注：download=True会自动下载到temp_source_dir/cifar-100-python
    train_dataset = CIFAR100(
        root=temp_source_dir,
        train=True,
        download=True,
        transform=None  # 不做预处理，直接获取PIL图像
    )
    test_dataset = CIFAR100(
        root=temp_source_dir,
        train=False,
        download=True,
        transform=None
    )
    print("原始数据下载及加载完成")

    # 3. 解析meta文件获取类别名称（核心：不依赖torchvision的meta属性）
    meta_file_path = os.path.join(temp_source_dir, "cifar-100-python", "meta")
    if not os.path.isfile(meta_file_path):
        raise FileNotFoundError(f"未找到meta文件，请检查路径：\n{meta_file_path}")
    class_names = load_cifar100_meta(meta_file_path)
    print(f"从meta文件解析到{len(class_names)}个类别名称（如：{class_names[:3]}...）")

    # 4. 按类别保存图像
    def save_split(dataset, save_dir, split_name):
        total = len(dataset)
        for idx, (img, label) in enumerate(dataset):
            # 进度提示（每1000张更新一次）
            if idx % 1000 == 0:
                print(f"处理{split_name}集: {idx}/{total} ({idx/total*100:.1f}%)")
            
            # 类别目录路径
            class_name = class_names[label]
            class_dir = os.path.join(save_dir, class_name)
            os.makedirs(class_dir, exist_ok=True)  # 确保类别目录存在
            
            # 保存图像（使用PNG格式，无损压缩）
            img_path = os.path.join(class_dir, f"{class_name}_{idx:05d}.png")  # 补零命名更规范
            img.save(img_path, "PNG")  # 显式指定格式，避免PIL自动判断出错

        print(f"{split_name}集处理完成，共{total}张图像\n")

    # 处理训练集和测试集
    save_split(train_dataset, train_save_dir, "训练")
    save_split(test_dataset, val_save_dir, "测试")

    # 清理临时文件（可选，保留可注释此行）
    shutil.rmtree(temp_source_dir)
    print(f"临时下载目录已清理: {temp_source_dir}")

    print(f"=== 所有操作完成 ===")
    print(f"最终数据路径: {target_cifar_dir}")
    print(f"训练集: {train_save_dir}（{len(train_dataset)}张）")
    print(f"测试集: {val_save_dir}（{len(test_dataset)}张）")

if __name__ == "__main__":
    # 目标根目录（根据你的实际路径修改，确保有写入权限）
    target_base_directory = "CL_baselines/CIL_LG_VLM/data"
    # 执行转换
    convert_cifar100(target_base_directory)