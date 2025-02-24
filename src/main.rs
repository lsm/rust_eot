use ndarray::Array2;
use ort::session::{builder::GraphOptimizationLevel, Session};
use std::{path::Path, time::Instant};
use tokenizers::Tokenizer;

const ONNX_FILENAME: &str = "./data/model_q8.onnx";
const TOKENIZER_FILENAME: &str = "./data/tokenizer.json";

fn initialize() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    // let local_path_onnx = download_from_hf_hub(HG_MODEL, ONNX_FILENAME);
    let session = Session::builder()?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_inter_threads(4)?
        .commit_from_file(ONNX_FILENAME)?;

    // let tokenizer = Tokenizer::from_pretrained(HF_MODEL, None)?;
    let tokenizer = Tokenizer::from_file(Path::new(env!("CARGO_MANIFEST_DIR")).join(TOKENIZER_FILENAME))?;

    let start_time = Instant::now();

    let text = "Hello, how are you today? Do you want to go to.";
    let encoding = tokenizer.encode(text, true)?;
    let input_ids = encoding.get_ids().iter().map(|&x| x as i64).collect::<Vec<_>>();

    let input_tensor = Array2::from_shape_vec((1, input_ids.len()), input_ids)?;
    let input_values = ort::inputs![input_tensor]?;
    let outputs = session.run(input_values)?;

    let val = outputs[0].view();
    let tensor: ndarray::Array<f32, _> = val.try_extract_tensor()?.to_owned();
    let eou_probability = tensor[0];

    let duration = start_time.elapsed();

    println!(
        "eou prediction: {{ eou_probability: {}, input: {}, duration: {:?} }}",
        eou_probability, text, duration
    );

    Ok(())
}

fn main() {
    let _ = initialize();
}
