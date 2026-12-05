#ifdef MNN_SUPPORT_FP16
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#endif

#define GLOBAL_SIZE_3_DIMS \
__private const int global_size_dim0, __private const int global_size_dim1, __private const int global_size_dim2,

#define DEAL_NON_UNIFORM_DIM3(input1, input2, input3)                                             \
    if (input1 >= global_size_dim0 || input2 >= global_size_dim1 || input3 >= global_size_dim2) { \
        return;                                                                                   \
    }

#ifdef ARGMAX
#define EXTREMA_IDENTITY (-INFINITY)
#define EXTREMA_BETTER(value, best) ((value) > (best))
#else
#define EXTREMA_IDENTITY INFINITY
#define EXTREMA_BETTER(value, best) ((value) < (best))
#endif

// An untouched lane has no index, even if a valid input equals the identity.
#define EXTREMA_SELECT(value, candidate, best, index) \
    if (EXTREMA_BETTER(value, best) || ((value) == (best) && (candidate) < (index))) { \
        (best) = (value); (index) = (candidate); \
    }

#define EXTREMA_SELECT4(value, candidate, best, index) \
    EXTREMA_SELECT((value).x, (candidate).x, (best).x, (index).x) \
    EXTREMA_SELECT((value).y, (candidate).y, (best).y, (index).y) \
    EXTREMA_SELECT((value).z, (candidate).z, (best).z, (index).z) \
    EXTREMA_SELECT((value).w, (candidate).w, (best).w, (index).w)


__kernel void argmax_buf(GLOBAL_SIZE_3_DIMS
                        __global const FLOAT* input,
                        __global int* output,
                        __private const int inside,
                        __private const int outside,
                        __private const int dim){
    const int x = get_global_id(0);
    const int y = get_global_id(1); // inside
    const int z = get_global_id(2); // outside
    
    DEAL_NON_UNIFORM_DIM3(x, y, z);
    int index = (int)INT_MAX;
    FLOAT maxValue = (FLOAT)EXTREMA_IDENTITY;
    const int offset = z * dim * inside + y;
#if ARGMAX_LOCAL_SIZE >= 4
    int lid = get_local_id(0);
    FLOAT local reduce[ARGMAX_LOCAL_SIZE];
    int local index_reduce[ARGMAX_LOCAL_SIZE];
        
    for (int i=lid; i < dim; i+=ARGMAX_LOCAL_SIZE) {
        FLOAT value = input[offset + i * inside];
        EXTREMA_SELECT(value, i, maxValue, index);
    }
    reduce[lid] = maxValue;
    index_reduce[lid] = index;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(int i = ARGMAX_LOCAL_SIZE/2; i > 0; i /= 2){
        if (lid < i){
            EXTREMA_SELECT(reduce[lid + i], index_reduce[lid + i], reduce[lid], index_reduce[lid]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if(lid == 0){
        output[z * inside + y] = index_reduce[0] == INT_MAX ? 0 : index_reduce[0];
    }
#else
    for(int i = 0; i < dim; ++i){
        FLOAT value = input[offset + i * inside];
        EXTREMA_SELECT(value, i, maxValue, index);
    }
    output[z * inside + y] = index == INT_MAX ? 0 : index;
#endif
}


__kernel void argmax_v4_buf(GLOBAL_SIZE_3_DIMS
                        __global const FLOAT* input,
                        __global int* output,
                        __private const int inside,
                        __private const int outside,
                        __private const int dim){
    const int x = get_global_id(0);
    const int groupY = get_global_id(1);
    const int z = get_global_id(2); // outside

    DEAL_NON_UNIFORM_DIM3(x, groupY, z);
    const int y = groupY << 2; // inside
    int4 index = (int4)INT_MAX;
    FLOAT4 maxValue = (FLOAT4)EXTREMA_IDENTITY;
    const int offset = z * dim * inside + y;
#if ARGMAX_LOCAL_SIZE >= 4
    int lid = get_local_id(0);
    FLOAT4 local reduce[ARGMAX_LOCAL_SIZE];
    int4 local index_reduce[ARGMAX_LOCAL_SIZE];
        
    for (int i=lid; i < dim; i+=ARGMAX_LOCAL_SIZE) {
        FLOAT4 value = vload4(0, input + offset + i * inside);
        EXTREMA_SELECT4(value, (int4)i, maxValue, index);
    }
    reduce[lid] = maxValue;
    index_reduce[lid] = index;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(int i = ARGMAX_LOCAL_SIZE/2; i > 0; i /= 2){
        if (lid < i){
            EXTREMA_SELECT4(reduce[lid + i], index_reduce[lid + i], reduce[lid], index_reduce[lid]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if(lid == 0){
        index = index_reduce[0];
        vstore4(select(index, (int4)0, index == INT_MAX), 0, output + z * inside + y);
    }
#else
    for(int i = 0; i < dim; ++i){
        FLOAT4 value = vload4(0, input + offset + i * inside);
        EXTREMA_SELECT4(value, (int4)i, maxValue, index);
    }
    vstore4(select(index, (int4)0, index == INT_MAX), 0, output + z * inside + y);
#endif
}
