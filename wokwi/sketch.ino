#include <avr/io.h>
#include <avr/interrupt.h>
#include <stdint.h>
#include "model.h"

#define WINDOW_SAMPLES 2048U
#define WINDOW_SHIFT   11
#define DC_INITIAL     256
#define BENCH_FLOAT    1
#define LED_STREAK     2

#define LED_IDLE   0
#define LED_NORMAL 1
#define LED_FAULT  2

typedef struct {
  uint32_t sum;
  uint32_t sum_sq;
  uint32_t sum_abs;
  uint32_t sum_diff2;
  uint16_t min;
  uint16_t max;
  uint16_t zc;
} acc_t;

static acc_t acc;
static acc_t ready;
static volatile uint8_t ready_flag = 0;
static volatile uint16_t n = 0;
static volatile uint16_t isr_max = 0;

static volatile uint16_t dc = DC_INITIAL;
static int16_t prev_dev = 0;
static uint16_t prev_x = 0;
static uint8_t first_sample = 1;

static uint8_t fan_on = 0;
static uint8_t fan_duty = 200;

static uint8_t detect = MODEL_TRAINED;
static uint8_t led_candidate = LED_IDLE;
static uint8_t led_streak = 0;

static volatile uint8_t float_pred = 0;

static void uart_init(void) {
  UCSR0A = (1 << U2X0);
  UBRR0H = 0;
  UBRR0L = 16;
  UCSR0B = (1 << TXEN0) | (1 << RXEN0);
  UCSR0C = (1 << UCSZ01) | (1 << UCSZ00);
}

static void uart_putc(char c) {
  while (!(UCSR0A & (1 << UDRE0))) { }
  UDR0 = c;
}

static void uart_puts(const char *s) {
  while (*s) uart_putc(*s++);
}

static void uart_put_u32(uint32_t v) {
  char buf[11];
  uint8_t i = 0;
  if (v == 0) { uart_putc('0'); return; }
  while (v > 0) { buf[i++] = '0' + (v % 10); v /= 10; }
  while (i > 0) uart_putc(buf[--i]);
}

static void uart_put_field(uint32_t v) {
  uart_put_u32(v);
  uart_putc(',');
}

static int16_t uart_getc_nonblock(void) {
  if (UCSR0A & (1 << RXC0)) return UDR0;
  return -1;
}

static void adc_init(void) {
  ADMUX = (1 << REFS0);
  DIDR0 = (1 << ADC0D);
  ADCSRB = 0;
  ADCSRA = (1 << ADEN) | (1 << ADATE) | (1 << ADPS2) | (1 << ADPS1) | (1 << ADPS0);
  ADCSRA |= (1 << ADSC);
}

static void timer1_init(void) {
  TCCR1A = 0;
  TCCR1B = (1 << CS11);
}

static void timer2_init(void) {
  TCCR2A = (1 << WGM21);
  TCCR2B = (1 << CS21) | (1 << CS20);
  OCR2A = 124;
  TIMSK2 = (1 << OCIE2A);
}

static uint16_t ticks_now(void) {
  uint8_t s = SREG;
  cli();
  uint16_t t = TCNT1;
  SREG = s;
  return t;
}

static void fan_init(void) {
  DDRD |= (1 << PD5) | (1 << PD6);
  PORTD &= ~(1 << PD6);
  TCCR0A = (1 << WGM01) | (1 << WGM00);
  TCCR0B = (1 << CS01) | (1 << CS00);
  OCR0B = 0;
}

static void fan_apply(void) {
  if (fan_on) {
    OCR0B = fan_duty;
    TCCR0A |= (1 << COM0B1);
  } else {
    TCCR0A &= ~(1 << COM0B1);
    PORTD &= ~(1 << PD5);
  }
}

static void leds_init(void) {
  DDRB |= (1 << PB0) | (1 << PB1);
  PORTB &= ~((1 << PB0) | (1 << PB1));
}

static void leds_set(uint8_t state) {
  if (state == LED_NORMAL) {
    PORTB |= (1 << PB0);
    PORTB &= ~(1 << PB1);
  } else if (state == LED_FAULT) {
    PORTB |= (1 << PB1);
    PORTB &= ~(1 << PB0);
  } else {
    PORTB &= ~((1 << PB0) | (1 << PB1));
  }
}

static void leds_update(uint8_t pred) {
  uint8_t state = LED_FAULT;
  if (pred == MODEL_CLASS_NORMAL) state = LED_NORMAL;
  else if (pred == MODEL_CLASS_OFF) state = LED_IDLE;

  if (state == led_candidate) {
    if (led_streak < 255) led_streak++;
  } else {
    led_candidate = state;
    led_streak = 1;
  }
  if (led_streak >= LED_STREAK) leds_set(state);
}

static void acc_reset(acc_t *a) {
  a->sum = 0; a->sum_sq = 0; a->sum_abs = 0; a->sum_diff2 = 0;
  a->min = 1023; a->max = 0; a->zc = 0;
}

ISR(TIMER2_COMPA_vect) {
  uint16_t t0 = TCNT1;

  uint8_t lo = ADCL;
  uint8_t hi = ADCH;
  uint16_t x = ((uint16_t)hi << 8) | lo;
  ADCSRA |= (1 << ADSC);

  int16_t dev = (int16_t)x - (int16_t)dc;
  uint16_t adev = (dev < 0) ? (uint16_t)(-dev) : (uint16_t)dev;

  acc.sum += x;
  acc.sum_sq += (uint32_t)adev * adev;
  acc.sum_abs += adev;
  if (x < acc.min) acc.min = x;
  if (x > acc.max) acc.max = x;

  if (!first_sample) {
    int16_t d = (int16_t)x - (int16_t)prev_x;
    uint16_t ad = (d < 0) ? (uint16_t)(-d) : (uint16_t)d;
    acc.sum_diff2 += (uint32_t)ad * ad;
    if ((dev > 0 && prev_dev < 0) || (dev < 0 && prev_dev > 0)) acc.zc++;
  }
  first_sample = 0;
  if (dev != 0) prev_dev = dev;
  prev_x = x;

  if (++n >= WINDOW_SAMPLES) {
    ready = acc;
    ready_flag = 1;
    dc = (uint16_t)(acc.sum >> WINDOW_SHIFT);
    acc_reset(&acc);
    n = 0;
  }

  uint16_t dt = TCNT1 - t0;
  if (dt > isr_max) isr_max = dt;
}

static uint16_t isqrt32(uint32_t v) {
  uint32_t res = 0;
  uint32_t bit = 1UL << 30;
  while (bit > v) bit >>= 2;
  while (bit != 0) {
    if (v >= res + bit) { v -= res + bit; res = (res >> 1) + bit; }
    else { res >>= 1; }
    bit >>= 2;
  }
  return (uint16_t)res;
}

static void print_header(void) {
  uart_puts("# acoustic_detector v2, fs=4000Hz, window=2048, tick=0.5us\r\n");
  uart_puts("# classes=" MODEL_CLASSES "\r\n");
  uart_puts("window,mean,rms,p2p,crest_x100,zcr,mad,diff_rms,fan,pred,feat_ticks,inf_ticks,inff_ticks,isr_ticks\r\n");
}

static void handle_command(int16_t c) {
  if (c == 'f') {
    fan_on = !fan_on;
    fan_apply();
  } else if (c >= '1' && c <= '9') {
    fan_duty = (uint8_t)((c - '0') * 255U / 10U);
    fan_apply();
  } else if (c == '0') {
    fan_duty = 255;
    fan_apply();
  } else if (c == 'd') {
    detect = !detect;
    led_streak = 0;
    leds_set(LED_IDLE);
  } else if (c == 'r') {
    if (!detect) PORTB ^= (1 << PB1);
  } else if (c == '?') {
    print_header();
  }
}

int main(void) {
  uart_init();
  adc_init();
  timer1_init();
  timer2_init();
  fan_init();
  leds_init();
  acc_reset(&acc);
  sei();

  print_header();

  uint32_t window_id = 0;
  acc_t w;
  uint16_t feat[MODEL_N_FEATURES];

  for (;;) {
    handle_command(uart_getc_nonblock());

    if (!ready_flag) continue;

    cli();
    w = ready;
    ready_flag = 0;
    uint16_t isr_ticks = isr_max;
    isr_max = 0;
    sei();

    uint16_t t0 = ticks_now();
    uint16_t mean = (uint16_t)(w.sum >> WINDOW_SHIFT);
    uint16_t rms = isqrt32(w.sum_sq >> WINDOW_SHIFT);
    uint16_t p2p = w.max - w.min;
    uint16_t half_p2p = p2p / 2;
    uint16_t crest_x100 = rms ? (uint16_t)((uint32_t)half_p2p * 100U / rms) : 0;
    uint16_t mad = (uint16_t)(w.sum_abs >> WINDOW_SHIFT);
    uint16_t diff_rms = isqrt32(w.sum_diff2 >> WINDOW_SHIFT);
    feat[F_RMS] = rms;
    feat[F_P2P] = p2p;
    feat[F_CREST] = crest_x100;
    feat[F_ZCR] = w.zc;
    feat[F_MAD] = mad;
    feat[F_DIFF] = diff_rms;
    uint16_t t1 = ticks_now();

    uint8_t pred = model_predict(feat);
    uint16_t t2 = ticks_now();

    uint16_t inff_ticks = 0;
#if BENCH_FLOAT && MODEL_TRAINED
    float ff[MODEL_N_FEATURES];
    uint16_t t3 = ticks_now();
    for (uint8_t i = 0; i < MODEL_N_FEATURES; i++) ff[i] = (float)feat[i];
    float_pred = model_predict_float(ff);
    inff_ticks = ticks_now() - t3;
#endif

    if (detect) leds_update(pred);
    else PORTB ^= (1 << PB0);

    uart_put_field(window_id++);
    uart_put_field(mean);
    uart_put_field(rms);
    uart_put_field(p2p);
    uart_put_field(crest_x100);
    uart_put_field(w.zc);
    uart_put_field(mad);
    uart_put_field(diff_rms);
    uart_put_field(fan_on);
    uart_put_field(pred);
    uart_put_field((uint16_t)(t1 - t0));
    uart_put_field((uint16_t)(t2 - t1));
    uart_put_field(inff_ticks);
    uart_put_u32(isr_ticks);
    uart_puts("\r\n");
  }
}
