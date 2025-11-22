import os
import shutil
from tqdm import tqdm

def reorganize_imagenet_r(original_root, target_root):
    """
    整理Imagenet-R数据集并生成类别数量统计文件
    - 输入：original_root = "/data15/data15_5/Public/Datasets/imagenet_r"
    - 输出：target_root = "data/imagenet_r"（含类别数量统计）
    """
    # 1. 路径定义
    original_train_dir = os.path.join(original_root, "train")
    original_test_dir = os.path.join(original_root, "test")
    target_train_dir = os.path.join(target_root, "train")
    target_test_dir = os.path.join(target_root, "test")

    # 2. 创建目标目录
    os.makedirs(target_train_dir, exist_ok=True)
    os.makedirs(target_test_dir, exist_ok=True)

    # 3. 解析类别映射（从README.txt提取synset_id→类别名）
    readme_path = os.path.join(original_root, "README.txt")
    if not os.path.exists(readme_path):
        raise FileNotFoundError(f"未找到README.txt: {readme_path}")
    
    class_mapping = {}
    with open(readme_path, "r") as f:
        for line in f.readlines():
            line = line.strip()
            if line.startswith("n0"):  # 匹配synset_id行（如n01443537 goldfish）
                parts = line.split(maxsplit=1)
                if len(parts) == 2:
                    synset_id, class_name = parts
                    class_mapping[synset_id] = class_name
    print(f"已解析{len(class_mapping)}个类别映射")

    # 4. 处理单数据集并统计类别数量
    def process_split(original_split_dir, target_split_dir, split_name):
        synset_dirs = [d for d in os.listdir(original_split_dir) 
                      if os.path.isdir(os.path.join(original_split_dir, d))]
        total_classes = len(synset_dirs)
        class_counts = {}  # 存储 {类别名: 图片数量}

        for synset_id in tqdm(synset_dirs, desc=f"处理{split_name}集"):
            class_name = class_mapping.get(synset_id, synset_id)
            src_img_dir = os.path.join(original_split_dir, synset_id)
            dst_class_dir = os.path.join(target_split_dir, class_name)
            os.makedirs(dst_class_dir, exist_ok=True)

            # 统计并复制图片
            img_count = 0
            for img_name in os.listdir(src_img_dir):
                img_ext = os.path.splitext(img_name)[-1].lower()
                if img_ext in ('.jpg', '.jpeg', '.png'):
                    src_img_path = os.path.join(src_img_dir, img_name)
                    dst_img_path = os.path.join(dst_class_dir, img_name)
                    shutil.copy2(src_img_path, dst_img_path)
                    img_count += 1
            class_counts[class_name] = img_count  # 记录该类别的图片数量

        # 生成类别数量统计文件
        count_file = os.path.join(target_split_dir, f"class_counts_{split_name}.txt")
        with open(count_file, "w") as f:
            # 按类别名排序输出
            for class_name in sorted(class_counts.keys()):
                f.write(f"{class_name}: {class_counts[class_name]}\n")
        print(f"{split_name}集类别数量已保存至：{count_file}")
        print(f"{split_name}集处理完成：{total_classes}个类别")
        return class_counts

    # 5. 执行整理（训练集+测试集）
    train_counts = process_split(original_train_dir, target_train_dir, "train")
    test_counts = process_split(original_test_dir, target_test_dir, "test")

    # 6. 输出总结信息
    total_train = sum(train_counts.values())
    total_test = sum(test_counts.values())
    print(f"\n=== 整理完成 ===")
    print(f"目标路径：{target_root}")
    print(f"训练集总图片数：{total_train}（{len(train_counts)}个类别）")
    print(f"测试集总图片数：{total_test}（{len(test_counts)}个类别）")
    print(f"类别数量统计文件已生成（train/class_counts_train.txt 和 test/class_counts_test.txt）")


if __name__ == "__main__":
    ORIGINAL_ROOT = "/data15/data15_5/Public/Datasets/imagenet_r"  # 原始数据路径
    TARGET_ROOT = "data/imagenet_r"  # 目标数据路径（与getdata匹配）
    reorganize_imagenet_r(ORIGINAL_ROOT, TARGET_ROOT)