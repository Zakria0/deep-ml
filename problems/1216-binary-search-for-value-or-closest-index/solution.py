def binary_search_closest(arr, target):
    # arr is sorted in non-decreasing order
    # return an integer index (or -1 for empty arr)
    if not arr:
        return -1
    
    lo, hi = 0, len(arr)-1
    while lo <= hi:
        mid = (lo + hi) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    
    if hi < 0:
        return lo
    elif lo >= len(arr):
        return hi
    
    if target - arr[hi] <= arr[lo] - target:
        return hi
    else:
        return lo
    