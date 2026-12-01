import warp as wp


@wp.kernel(enable_backward=False)
def sort_rows(ids: wp.array2d[int], counts: wp.array[int]):
    world = wp.tid()
    for idx in range(1, counts[world]):
        row = ids[world, idx]
        insertion = int(idx)
        while insertion > 0:
            left = ids[world, insertion - 1]
            if left <= row:
                break
            ids[world, insertion] = left
            insertion -= 1
        ids[world, insertion] = row
