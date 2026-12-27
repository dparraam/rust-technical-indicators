//! Zero-dependency technical indicators in pure Rust.

pub fn ema(prices: &[f64], period: usize) -> Vec<f64> {
    let n = prices.len();
    let mut out = vec![0.0; n];
    if period == 0 || n < period {
        return out;
    }
    let mut ema = prices[..period].iter().sum::<f64>() / period as f64;
    out[period - 1] = ema;
    let mult = 2.0 / (period as f64 + 1.0);
    for i in period..n {
        ema = (prices[i] - ema) * mult + ema;
        out[i] = ema;
    }
    out
}

pub fn sma(values: &[f64], period: usize) -> Vec<f64> {
    let n = values.len();
    let mut out = vec![0.0; n];
    if period == 0 || n < period {
        return out;
    }
    let p = period as f64;
    let mut sum: f64 = values[..period].iter().sum();
    out[period - 1] = sum / p;
    for i in period..n {
        sum += values[i] - values[i - period];
        out[i] = sum / p;
    }
    out
}

pub fn rsi(closes: &[f64], period: usize) -> Vec<f64> {
    let n = closes.len();
    let mut out = vec![50.0; n];
    if period == 0 || n <= period {
        return out;
    }
    let mut gain = 0.0;
    let mut loss = 0.0;
    for i in 1..=period {
        let d = closes[i] - closes[i - 1];
        if d > 0.0 {
            gain += d;
        } else {
            loss += -d;
        }
    }
    let p = period as f64;
    gain /= p;
    loss /= p;
    out[period] = rsi_from(gain, loss);
    for i in (period + 1)..n {
        let d = closes[i] - closes[i - 1];
        let g = if d > 0.0 { d } else { 0.0 };
        let l = if d < 0.0 { -d } else { 0.0 };
        gain = (gain * (p - 1.0) + g) / p;
        loss = (loss * (p - 1.0) + l) / p;
        out[i] = rsi_from(gain, loss);
    }
    out
}

fn rsi_from(gain: f64, loss: f64) -> f64 {
    if loss == 0.0 {
        100.0
    } else {
        100.0 - 100.0 / (1.0 + gain / loss)
    }
}

fn true_range(high: f64, low: f64, prev_close: f64) -> f64 {
    (high - low)
        .max((high - prev_close).abs())
        .max((low - prev_close).abs())
}

pub fn atr(highs: &[f64], lows: &[f64], closes: &[f64], period: usize) -> Vec<f64> {
    let n = closes.len();
    let mut out = vec![0.0; n];
    if period == 0 || n <= period || highs.len() < n || lows.len() < n {
        return out;
    }
    let p = period as f64;
    let mut atr =
        (1..=period).map(|i| true_range(highs[i], lows[i], closes[i - 1])).sum::<f64>() / p;
    out[period] = atr;
    for i in (period + 1)..n {
        let tr = true_range(highs[i], lows[i], closes[i - 1]);
        atr = (atr * (p - 1.0) + tr) / p;
        out[i] = atr;
    }
    out
}

pub fn adx(highs: &[f64], lows: &[f64], closes: &[f64], period: usize) -> Vec<f64> {
    let n = closes.len();
    let mut out = vec![0.0; n];
    if period == 0 || n < period * 2 + 1 || highs.len() < n || lows.len() < n {
        return out;
    }
    let (mut str_, mut spdm, mut smdm) = (0.0, 0.0, 0.0);
    for i in 1..=period {
        str_ += true_range(highs[i], lows[i], closes[i - 1]);
        let up = highs[i] - highs[i - 1];
        let down = lows[i - 1] - lows[i];
        if up > down && up > 0.0 {
            spdm += up;
        }
        if down > up && down > 0.0 {
            smdm += down;
        }
    }
    let p = period as f64;
    let (mut sum_dx, mut cnt_dx, mut adx_val) = (0.0, 0usize, 0.0);
    for i in period..n {
        if i > period {
            let tr = true_range(highs[i], lows[i], closes[i - 1]);
            let up = highs[i] - highs[i - 1];
            let down = lows[i - 1] - lows[i];
            let pdm = if up > down && up > 0.0 { up } else { 0.0 };
            let mdm = if down > up && down > 0.0 { down } else { 0.0 };
            str_ = str_ - str_ / p + tr;
            spdm = spdm - spdm / p + pdm;
            smdm = smdm - smdm / p + mdm;
        }
        if str_ == 0.0 {
            continue;
        }
        let pdi = spdm / str_ * 100.0;
        let mdi = smdm / str_ * 100.0;
        let sum = pdi + mdi;
        let dx = if sum == 0.0 {
            0.0
        } else {
            (pdi - mdi).abs() / sum * 100.0
        };
        cnt_dx += 1;
        if cnt_dx <= period {
            sum_dx += dx;
            if cnt_dx == period {
                adx_val = sum_dx / p;
            }
        } else {
            adx_val = (adx_val * (p - 1.0) + dx) / p;
        }
        if i >= period * 2 {
            out[i] = adx_val;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sma_basic() {
        let v = [1.0, 2.0, 3.0, 4.0, 5.0];
        let s = sma(&v, 3);
        assert!((s[2] - 2.0).abs() < 1e-9);
        assert!((s[4] - 4.0).abs() < 1e-9);
    }

    #[test]
    fn ema_seed_and_growth() {
        let v = vec![10.0; 50];
        let e = ema(&v, 10);
        assert!((e[9] - 10.0).abs() < 1e-9);
        assert!((e[49] - 10.0).abs() < 1e-9);
    }

    #[test]
    fn rsi_uptrend_high() {
        let v: Vec<f64> = (0..30).map(|i| i as f64 + 1.0).collect();
        let r = rsi(&v, 14);
        assert!(r[29] > 90.0);
    }

    #[test]
    fn atr_and_adx_no_nan() {
        let h: Vec<f64> = (0..80).map(|i| 100.0 + i as f64 * 0.5 + 1.0).collect();
        let l: Vec<f64> = (0..80).map(|i| 100.0 + i as f64 * 0.5 - 1.0).collect();
        let c: Vec<f64> = (0..80).map(|i| 100.0 + i as f64 * 0.5).collect();
        let a = atr(&h, &l, &c, 14);
        let x = adx(&h, &l, &c, 14);
        assert!(a[20] > 0.0 && a[20].is_finite());
        assert!(x[40] > 0.0 && x[40].is_finite());
    }
}
