#ifndef VANITY_EXPANDED_H
#define VANITY_EXPANDED_H

#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

void* gpu_expanded_init(int id, const uint8_t *patterns, uint64_t patterns_len, bool case_insensitive);
void  gpu_expanded_set_sieve(void *ctx, const uint8_t *sieve_blob, uint64_t sieve_len, unsigned long long active_mask);
void  gpu_expanded_launch(void *ctx, const uint8_t *seed);
int   gpu_expanded_query(void *ctx);
/* out layout (48 bytes): [centre_scalar:32][offset_i64:8][attempts_u64:8] */
void  gpu_expanded_read(void *ctx, uint8_t *out);
void  gpu_expanded_destroy(void *ctx);

#ifdef __cplusplus
}
#endif

#endif
