#ifndef MODEL_H
#define MODEL_H

#include <stdint.h>

#define MODEL_TRAINED 0
#define MODEL_N_FEATURES 6
#define MODEL_N_CLASSES 0
#define MODEL_CLASS_NORMAL 255
#define MODEL_CLASS_OFF 255
#define MODEL_CLASSES "none"

#define F_RMS 0
#define F_P2P 1
#define F_CREST 2
#define F_ZCR 3
#define F_MAD 4
#define F_DIFF 5

static inline uint8_t model_predict(const uint16_t *f) {
  (void)f;
  return 255;
}

static inline uint8_t model_predict_float(const float *f) {
  (void)f;
  return 255;
}

#endif
