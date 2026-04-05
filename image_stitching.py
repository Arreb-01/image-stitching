"""
图像特征点提取与拼接工具
支持多图片配置，使用SIFT/ORB进行特征点检测、匹配和图像拼接

使用方法:
    1. 修改下方 IMAGE_PAIRS 配置来切换不同图片
    2. 运行: python image_stitching.py
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
import os

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# ==================== 配置区域：修改这里切换图片 ====================
# 可以添加多组图片对，脚本会处理所有配置的图片对
IMAGE_PAIRS = [
    # 示例配置，请根据实际图片文件名修改
    # {
    #     "name": "scene1",
    #     "img1": "image1.jpg",
    #     "img2": "image2.jpg",
    # },
]

# 特征检测方法: 'SIFT' 或 'ORB'
FEATURE_METHOD = 'SIFT'

# ==================================================================


def detect_and_visualize_keypoints(image_path, method='SIFT'):
    """特征点检测并可视化"""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"无法加载图像: {image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if method.upper() == 'SIFT':
        detector = cv2.SIFT_create()
    elif method.upper() == 'ORB':
        detector = cv2.ORB_create(nfeatures=5000)
    else:
        raise ValueError(f"不支持的method: {method}")

    keypoints, descriptors = detector.detectAndCompute(gray, None)
    print(f"  {method}: 检测到 {len(keypoints)} 个特征点")

    img_with_kp = cv2.drawKeypoints(
        img, keypoints, None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
        color=(0, 255, 0)
    )

    return img, gray, keypoints, descriptors, img_with_kp


def match_features(descriptors1, descriptors2, method='SIFT', ratio_threshold=0.75):
    """特征点匹配"""
    if method.upper() == 'SIFT':
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=50)
        matcher = cv2.FlannBasedMatcher(index_params, search_params)
        matches = matcher.knnMatch(descriptors1, descriptors2, k=2)
    else:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        matches = matcher.knnMatch(descriptors1, descriptors2, k=2)

    good_matches = []
    for match_pair in matches:
        if len(match_pair) == 2:
            m, n = match_pair
            if m.distance < ratio_threshold * n.distance:
                good_matches.append(m)

    print(f"  匹配点数: {len(good_matches)}")
    return good_matches


def visualize_matches(img1, kp1, img2, kp2, matches, title="特征点匹配"):
    """可视化匹配结果"""
    match_img = cv2.drawMatches(
        img1, kp1, img2, kp2, matches[:50], None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        matchColor=(0, 255, 0),
        singlePointColor=(255, 0, 0)
    )
    match_img_rgb = cv2.cvtColor(match_img, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(15, 6))
    plt.imshow(match_img_rgb)
    plt.title(f'{title} (显示前50个, 共{len(matches)}个匹配)', fontsize=14)
    plt.axis('off')
    plt.tight_layout()
    return plt.gcf()


def compute_homography_and_stitch(img1, kp1, img2, kp2, matches):
    """计算单应性矩阵并完成图像拼接"""
    if len(matches) < 4:
        raise ValueError("匹配点不足，至少需要4个点来计算单应性矩阵")

    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    mask_matches = mask.ravel().tolist()
    inliers = sum(mask_matches)
    print(f"  RANSAC内点数: {inliers}/{len(matches)} ({inliers/len(matches)*100:.1f}%)")

    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    # 计算拼接后的画布大小
    corners1 = np.float32([[0, 0], [0, h1], [w1, h1], [w1, 0]]).reshape(-1, 1, 2)
    corners2 = np.float32([[0, 0], [0, h2], [w2, h2], [w2, 0]]).reshape(-1, 1, 2)

    corners1_transformed = cv2.perspectiveTransform(corners1, H)
    all_corners = np.concatenate((corners2, corners1_transformed), axis=0)

    [x_min, y_min] = np.int32(all_corners.min(axis=0).ravel() - 0.5)
    [x_max, y_max] = np.int32(all_corners.max(axis=0).ravel() + 0.5)

    translation = np.array([[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]])

    result = cv2.warpPerspective(
        img1, translation.dot(H),
        (x_max - x_min, y_max - y_min)
    )

    # 融合图像
    result[-y_min:h2-y_min if h2-y_min < result.shape[0] else result.shape[0],
           -x_min:w2-x_min if w2-x_min < result.shape[1] else result.shape[1]] = img2

    return result, H, inliers


def visualize_stitched_panorama(stitched_img, title="图像拼接结果"):
    """可视化拼接结果"""
    stitched_rgb = cv2.cvtColor(stitched_img, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(16, 8))
    plt.imshow(stitched_rgb)
    plt.title(title, fontsize=16)
    plt.axis('off')
    plt.tight_layout()
    return plt.gcf()


def process_image_pair(pair_config, method):
    """处理单对图像"""
    name = pair_config["name"]
    img1_path = pair_config["img1"]
    img2_path = pair_config["img2"]

    print(f"\n{'='*60}")
    print(f"处理: {name}")
    print(f"图像1: {img1_path}")
    print(f"图像2: {img2_path}")
    print(f"方法: {method}")
    print(f"{'='*60}")

    # 检查文件是否存在
    if not os.path.exists(img1_path):
        print(f"错误: 找不到文件 {img1_path}")
        return
    if not os.path.exists(img2_path):
        print(f"错误: 找不到文件 {img2_path}")
        return

    # 生成文件名前缀
    prefix = name.replace(" ", "_")

    # ========== 任务1&2: 特征点检测 ==========
    print("\n【任务1&2】特征点检测...")

    img1, gray1, kp1, desc1, img1_kp = detect_and_visualize_keypoints(img1_path, method)
    img2, gray2, kp2, desc2, img2_kp = detect_and_visualize_keypoints(img2_path, method)

    # 可视化特征点
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    img1_kp_rgb = cv2.cvtColor(img1_kp, cv2.COLOR_BGR2RGB)
    img2_kp_rgb = cv2.cvtColor(img2_kp, cv2.COLOR_BGR2RGB)

    axes[0].imshow(img1_kp_rgb)
    axes[0].set_title(f'图像1 - {method}特征点 ({len(kp1)}个)', fontsize=14)
    axes[0].axis('off')

    axes[1].imshow(img2_kp_rgb)
    axes[1].set_title(f'图像2 - {method}特征点 ({len(kp2)}个)', fontsize=14)
    axes[1].axis('off')

    plt.suptitle(f'{name} - 特征点检测', fontsize=16)
    plt.tight_layout()
    kp_file = f"{prefix}_keypoints.jpg"
    plt.savefig(kp_file, dpi=150, bbox_inches='tight')
    print(f"  保存: {kp_file}")
    plt.close()

    # ========== 任务3: 特征匹配 ==========
    print("\n【任务3】特征点匹配...")

    matches = match_features(desc1, desc2, method)

    fig = visualize_matches(img1, kp1, img2, kp2, matches, f'{name} - {method}特征匹配')
    match_file = f"{prefix}_matches.jpg"
    plt.savefig(match_file, dpi=150, bbox_inches='tight')
    print(f"  保存: {match_file}")
    plt.close()

    # ========== 图像拼接 ==========
    print("\n【任务3续】计算几何变换并拼接...")

    stitched, H, inliers = compute_homography_and_stitch(img1, kp1, img2, kp2, matches)

    print(f"\n单应性矩阵 H:")
    print(H)

    fig = visualize_stitched_panorama(stitched, f'{name} - 拼接全景图')
    panorama_file = f"{prefix}_panorama.jpg"
    plt.savefig(panorama_file, dpi=150, bbox_inches='tight')
    print(f"  保存: {panorama_file}")
    plt.close()

    print(f"\n{name} 处理完成！")


def main():
    """主函数"""
    print("=" * 60)
    print("图像特征点提取与拼接")
    print("=" * 60)

    if not IMAGE_PAIRS:
        print("\n错误: 请在脚本中配置 IMAGE_PAIRS")
        return

    total_pairs = len(IMAGE_PAIRS)
    print(f"\n共配置 {total_pairs} 组图像")

    for i, pair in enumerate(IMAGE_PAIRS, 1):
        print(f"\n进度: [{i}/{total_pairs}]")
        process_image_pair(pair, FEATURE_METHOD)

    print("\n" + "=" * 60)
    print("全部完成！")
    print("=" * 60)


def show_available_images():
    """显示当前目录下的可用图片"""
    print("\n当前目录下的图片文件:")
    images = [f for f in os.listdir('.') if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    for img in sorted(images):
        print(f"  - {img}")


if __name__ == "__main__":
    # 如果是第一次运行，显示可用图片
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == '--list':
        show_available_images()
    else:
        main()
        print("\n提示: 使用 'python image_stitching.py --list' 查看可用图片")
