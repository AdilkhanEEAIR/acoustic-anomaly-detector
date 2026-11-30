#ifndef MODEL_H
#define MODEL_H

#include <stdint.h>

#define MODEL_TRAINED 1
#define MODEL_N_FEATURES 6
#define MODEL_N_CLASSES 4
#define MODEL_CLASS_NORMAL 1
#define MODEL_CLASS_OFF 2
#define MODEL_CLASSES "imbalance,normal,off,rubbing"

#define F_RMS 0
#define F_P2P 1
#define F_CREST 2
#define F_ZCR 3
#define F_MAD 4
#define F_DIFF 5

static inline uint8_t model_predict(const uint16_t *f) {
  if (f[F_ZCR] <= 407) {
    if (f[F_RMS] <= 32) {
      return 1;
    } else {
      return 1;
    }
  } else {
    if (f[F_MAD] <= 13) {
      if (f[F_MAD] <= 9) {
        return 2;
      } else {
        return 0;
      }
    } else {
      if (f[F_ZCR] <= 416) {
        return 3;
      } else {
        return 3;
      }
    }
  }
}

static inline uint8_t model_predict_float(const float *f) {
  if (f[F_ZCR] <= 407.5000f) {
    if (f[F_RMS] <= 32.5000f) {
      return 1;
    } else {
      return 1;
    }
  } else {
    if (f[F_MAD] <= 13.5000f) {
      if (f[F_MAD] <= 9.5000f) {
        return 2;
      } else {
        return 0;
      }
    } else {
      if (f[F_ZCR] <= 416.5000f) {
        return 3;
      } else {
        return 3;
      }
    }
  }
}

#endif
