def infer_latent_shape(cfg):
    """
    从 cfg 中推断 latent 高宽、序列长度和 patch size（相对于原图）。
    返回 (latent_H, latent_W, seq_len, patch_size)
    """
    # cfg 是字典格式，直接访问
    image_size = cfg['data']['image_size']
    down_ratio = cfg['vae']['downsample_ratio']

    # 断言能整除，否则取整（并警告）
    if image_size % down_ratio != 0:
        # 保守做法：向下取整
        latent_H = image_size // down_ratio
        latent_W = image_size // down_ratio
    else:
        latent_H = image_size // down_ratio
        latent_W = latent_H

    seq_len = latent_H * latent_W
    patch_size = down_ratio  # 例如 down_ratio=16 -> patch_size=16 (相对原图)

    return latent_H, latent_W, seq_len, patch_size