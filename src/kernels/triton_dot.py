import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _flash_dot_matvec_kernel(
    r_ptr,
    c_ptr,
    v_ptr,
    r_stat_ptr,
    c_stat_ptr,
    r_aux_ptr,
    c_aux_ptr,
    partial_ptr,
    n_rows,
    n_cols,
    out_rows,
    n_targets,
    gamma,
    d_stride,
    n_c_tiles,
    r_index_offset,
    c_index_offset,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
    D_CHUNKS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SPLIT_N: tl.constexpr,
    KERNEL_TYPE: tl.constexpr,
    ARC_ORDER: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
    SELF_GRAM: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_s = tl.program_id(1)
    target = tl.program_id(2)
    rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    row_mask = rows < n_rows
    base_tiles = n_c_tiles // SPLIT_N
    remainder = n_c_tiles % SPLIT_N
    tile_start = pid_s * base_tiles + tl.minimum(pid_s, remainder)
    tile_end = tile_start + base_tiles + (pid_s < remainder).to(tl.int32)
    acc = tl.zeros((BLOCK_R,), dtype=tl.float32)
    r_stat = tl.load(r_stat_ptr + rows, mask=row_mask, other=0.0)
    if KERNEL_TYPE == 3:
        r_aux = tl.load(r_aux_ptr + rows, mask=row_mask, other=0.0)
    log2e = 1.4426950408889634
    for c_tile in range(tile_start, tile_end):
        cols = c_tile * BLOCK_C + tl.arange(0, BLOCK_C)
        col_mask = cols < n_cols
        dot = tl.zeros((BLOCK_R, BLOCK_C), dtype=tl.float32)
        for d_chunk in tl.static_range(D_CHUNKS):
            ds = d_chunk * BLOCK_D + tl.arange(0, BLOCK_D)
            r_chunk = tl.load(
                r_ptr + rows[:, None] * d_stride + ds[None, :],
                mask=row_mask[:, None],
                other=0.0,
            )
            c_chunk = tl.load(
                c_ptr + cols[:, None] * d_stride + ds[None, :],
                mask=col_mask[:, None],
                other=0.0,
            )
            dot = tl.dot(r_chunk, tl.trans(c_chunk), acc=dot, allow_tf32=ALLOW_TF32)
        c_stat = tl.load(c_stat_ptr + cols, mask=col_mask, other=0.0)
        if KERNEL_TYPE == 0:
            exponent = dot * (2.0 * gamma * log2e) + r_stat[:, None] + c_stat[None, :]
            k = tl.math.exp2(tl.minimum(exponent, 0.0))
        elif KERNEL_TYPE == 1:
            dist2 = tl.maximum(r_stat[:, None] + c_stat[None, :] - 2.0 * dot, 0.0)
            k = tl.math.exp2(-gamma * log2e * tl.sqrt(dist2))
        elif KERNEL_TYPE == 2:
            dist2 = tl.maximum(r_stat[:, None] + c_stat[None, :] - 2.0 * dot, 0.0)
            k = 1.0 / (1.0 + gamma * dist2)
        else:
            c_aux = tl.load(c_aux_ptr + cols, mask=col_mask, other=0.0)
            cos_theta = dot * r_aux[:, None] * c_aux[None, :]
            cos_theta = tl.minimum(tl.maximum(cos_theta, -1.0), 1.0)
            theta = libdevice.acos(cos_theta)
            valid = (r_stat[:, None] > 0.0) & (c_stat[None, :] > 0.0)
            if ARC_ORDER == 0:
                k = 1.0 - theta / 3.141592653589793
            else:
                sin_theta = tl.sqrt(tl.maximum(1.0 - cos_theta * cos_theta, 0.0))
                k = r_stat[:, None] * c_stat[None, :] * (
                    sin_theta + (3.141592653589793 - theta) * cos_theta
                ) / 3.141592653589793
            k = tl.where(valid, k, 0.0)
        if SELF_GRAM:
            diagonal = (rows + r_index_offset)[:, None] == (cols + c_index_offset)[None, :]
            if KERNEL_TYPE <= 2:
                self_value = tl.full((BLOCK_R, BLOCK_C), 1.0, tl.float32)
            elif ARC_ORDER == 0:
                self_value = tl.where(valid, 1.0, 0.0)
            else:
                self_value = tl.where(valid, r_stat[:, None] * c_stat[None, :], 0.0)
            k = tl.where(diagonal, self_value, k)
        values = tl.load(
            v_ptr + cols * n_targets + target,
            mask=col_mask,
            other=0.0,
        )
        acc += tl.sum(k * values[None, :], axis=1)
    offsets = (pid_s * out_rows + rows) * n_targets + target
    tl.store(partial_ptr + offsets, acc, mask=row_mask)


@triton.jit
def _flash_dot_matvec_hoisted_kernel(
    r_ptr,
    c_ptr,
    v_ptr,
    r_stat_ptr,
    c_stat_ptr,
    r_aux_ptr,
    c_aux_ptr,
    partial_ptr,
    n_rows,
    n_cols,
    out_rows,
    n_targets,
    gamma,
    d_stride,
    n_c_tiles,
    r_index_offset,
    c_index_offset,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
    D_LOAD: tl.constexpr,
    SPLIT_N: tl.constexpr,
    KERNEL_TYPE: tl.constexpr,
    ARC_ORDER: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
    SELF_GRAM: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_s = tl.program_id(1)
    target = tl.program_id(2)
    rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    row_mask = rows < n_rows
    ds = tl.arange(0, D_LOAD)
    d_mask = ds < d_stride
    r_all = tl.load(
        r_ptr + rows[:, None] * d_stride + ds[None, :],
        mask=row_mask[:, None] & d_mask[None, :],
        other=0.0,
    )
    base_tiles = n_c_tiles // SPLIT_N
    remainder = n_c_tiles % SPLIT_N
    tile_start = pid_s * base_tiles + tl.minimum(pid_s, remainder)
    tile_end = tile_start + base_tiles + (pid_s < remainder).to(tl.int32)
    acc = tl.zeros((BLOCK_R,), dtype=tl.float32)
    r_stat = tl.load(r_stat_ptr + rows, mask=row_mask, other=0.0)
    if KERNEL_TYPE == 3:
        r_aux = tl.load(r_aux_ptr + rows, mask=row_mask, other=0.0)
    log2e = 1.4426950408889634
    for c_tile in range(tile_start, tile_end):
        cols = c_tile * BLOCK_C + tl.arange(0, BLOCK_C)
        col_mask = cols < n_cols
        c_all = tl.load(
            c_ptr + cols[:, None] * d_stride + ds[None, :],
            mask=col_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        dot = tl.dot(r_all, tl.trans(c_all), allow_tf32=ALLOW_TF32)
        c_stat = tl.load(c_stat_ptr + cols, mask=col_mask, other=0.0)
        if KERNEL_TYPE == 0:
            exponent = dot * (2.0 * gamma * log2e) + r_stat[:, None] + c_stat[None, :]
            k = tl.math.exp2(tl.minimum(exponent, 0.0))
        elif KERNEL_TYPE == 1:
            dist2 = tl.maximum(r_stat[:, None] + c_stat[None, :] - 2.0 * dot, 0.0)
            k = tl.math.exp2(-gamma * log2e * tl.sqrt(dist2))
        elif KERNEL_TYPE == 2:
            dist2 = tl.maximum(r_stat[:, None] + c_stat[None, :] - 2.0 * dot, 0.0)
            k = 1.0 / (1.0 + gamma * dist2)
        else:
            c_aux = tl.load(c_aux_ptr + cols, mask=col_mask, other=0.0)
            cos_theta = tl.minimum(tl.maximum(dot * r_aux[:, None] * c_aux[None, :], -1.0), 1.0)
            theta = libdevice.acos(cos_theta)
            valid = (r_stat[:, None] > 0.0) & (c_stat[None, :] > 0.0)
            if ARC_ORDER == 0:
                k = 1.0 - theta / 3.141592653589793
            else:
                sin_theta = tl.sqrt(tl.maximum(1.0 - cos_theta * cos_theta, 0.0))
                k = r_stat[:, None] * c_stat[None, :] * (
                    sin_theta + (3.141592653589793 - theta) * cos_theta
                ) / 3.141592653589793
            k = tl.where(valid, k, 0.0)
        if SELF_GRAM:
            diagonal = (rows + r_index_offset)[:, None] == (cols + c_index_offset)[None, :]
            if KERNEL_TYPE <= 2:
                self_value = tl.full((BLOCK_R, BLOCK_C), 1.0, tl.float32)
            elif ARC_ORDER == 0:
                self_value = tl.where(valid, 1.0, 0.0)
            else:
                self_value = tl.where(valid, r_stat[:, None] * c_stat[None, :], 0.0)
            k = tl.where(diagonal, self_value, k)
        values = tl.load(v_ptr + cols * n_targets + target, mask=col_mask, other=0.0)
        acc += tl.sum(k * values[None, :], axis=1)
    tl.store(partial_ptr + (pid_s * out_rows + rows) * n_targets + target, acc, mask=row_mask)
