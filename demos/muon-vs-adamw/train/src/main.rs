//! Writes the digits the muon-vs-adamw demo trains on and tests with:
//! the first 600 digits of MNIST's training set into `../data/train.txt`
//! and the first 200 of its test set into `../data/test.txt`, one digit
//! per line: its label (0 to 9), then its 196 pixels (0 to 255, row by
//! row), each the rounded mean of a 2 x 2 block of the 28 x 28 digit, so
//! the network the page trains in X_eTaL is small enough to train live.
//! MNIST (LeCun, Cortes and Burges) is fetched into work/mnist by
//! scripts/mnist.sh and is not committed; these few hundred digits are.
//! The networks themselves are trained by the demo, in X_eTaL.

const TRAIN: usize = 600;
const TEST: usize = 200;

/// An IDX file's payload after its header.
fn idx(path: &str, header: usize) -> Vec<u8> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e} (run scripts/mnist.sh first)"));
    b[header..].to_vec()
}

/// A 28 x 28 digit averaged over 2 x 2 blocks: 14 x 14, rounded half up.
fn pooled(px: &[u8]) -> Vec<u32> {
    (0..14)
        .flat_map(|r| (0..14).map(move |c| (r, c)))
        .map(|(r, c)| {
            let at = |dr: usize, dc: usize| px[(2 * r + dr) * 28 + 2 * c + dc] as u32;
            (at(0, 0) + at(0, 1) + at(1, 0) + at(1, 1) + 2) / 4
        })
        .collect()
}

/// The first `n` digits of a set, one line each: the label, then the pixels.
fn lines(dir: &str, set: &str, n: usize) -> String {
    let img = idx(&format!("{dir}/{set}-images-idx3-ubyte"), 16);
    let lab = idx(&format!("{dir}/{set}-labels-idx1-ubyte"), 8);
    (0..n)
        .map(|i| {
            let px: Vec<String> = pooled(&img[i * 784..(i + 1) * 784]).iter().map(|p| p.to_string()).collect();
            format!("{} {}\n", lab[i], px.join(" "))
        })
        .collect()
}

fn main() {
    let here = env!("CARGO_MANIFEST_DIR");
    let mnist = format!("{here}/../../../work/mnist");
    let data = format!("{here}/../data");
    std::fs::create_dir_all(&data).expect("data/");
    std::fs::write(format!("{data}/train.txt"), lines(&mnist, "train", TRAIN)).expect("write data/train.txt");
    std::fs::write(format!("{data}/test.txt"), lines(&mnist, "t10k", TEST)).expect("write data/test.txt");
    eprintln!("wrote data/train.txt ({TRAIN} digits) and data/test.txt ({TEST}), 14 x 14");
}

#[cfg(test)]
mod tests {
    use super::pooled;

    #[test]
    fn a_block_is_its_rounded_mean() {
        let mut px = vec![0u8; 784];
        px[0] = 1;
        px[1] = 2;
        px[28] = 3;
        px[29] = 4;
        px[783] = 255;
        let p = pooled(&px);
        assert_eq!(p.len(), 196);
        assert_eq!(p[0], 3); // (1 + 2 + 3 + 4 + 2) / 4 = 12 / 4
        assert_eq!(p[195], 64); // (255 + 2) / 4
        assert_eq!(p[1..195].iter().sum::<u32>(), 0);
    }
}
