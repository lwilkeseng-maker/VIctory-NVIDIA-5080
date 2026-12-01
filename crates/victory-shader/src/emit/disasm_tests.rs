//! A tool more than a test: `VICTORY_DISASM_FILE=<container>` prints the
//! console program of a shader container (`.cdxil`, as `VICTORY_DUMP_MATCH`
//! writes them) by IR block, with the BVH node tests marked, so a traversal
//! loop the ray-query lift refuses can be read. Run with
//! `cargo test -p victory-shader --lib disasm_tests -- --ignored --nocapture`.

use super::{Container, FourCC};
use crate::ir::Exit;

#[test]
#[ignore = "a tool: prints VICTORY_DISASM_FILE's program"]
fn print_program_by_block() {
    let Some(path) = std::env::var_os("VICTORY_DISASM_FILE") else {
        eprintln!("VICTORY_DISASM_FILE not set");
        return;
    };
    let bytes = std::fs::read(&path).expect("container");
    let c = Container::parse(&bytes).expect("container parses");
    let dxil = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)).expect("a DXIL part");
    let native = crate::native_programs(dxil.data)
        .expect("native programs")
        .into_iter()
        .next()
        .expect("a program");
    let p = crate::spill::build(&native).expect("program builds");
    let st = crate::structure::structure(&p).ok();
    let res = crate::resource::track(&p, &native.layout, native.stage, st.as_ref()).ok();
    let bvh: std::collections::HashSet<(usize, usize)> =
        res.as_ref().map(|r| r.bvh.iter().map(|&(s, _)| s).collect()).unwrap_or_default();
    println!("stage {:?} wave64 {} blocks {}", native.stage, native.wave64, p.blocks.len());
    for rp in &native.layout {
        println!("layout {rp:?}");
    }
    for (b, block) in p.blocks.iter().enumerate() {
        let exit = match block.exit {
            Exit::Jump(t) => format!("jump {t}"),
            Exit::Branch { taken, not_taken } => format!("branch taken {taken} else {not_taken}"),
            ref e => format!("{e:?}"),
        };
        println!("\n# block {b} @{:#x} preds {:?} phis {} -> {exit}", block.offset, block.preds, block.phis.len());
        if std::env::var_os("VICTORY_DISASM_PHIS").is_some() {
            for phi in &block.phis {
                let args: Vec<u32> = phi.args.iter().map(|a| a.0).collect();
                println!("  phi v{} {:?} <- {:?}", phi.value.0, phi.reg, args);
            }
        }
        for (i, inst) in block.insts.iter().enumerate() {
            let mark = if bvh.contains(&(b, i)) { "  <== BVH" } else { "" };
            let reads: Vec<u32> = inst.reads.iter().map(|r| r.1.0).collect();
            let writes: Vec<u32> = inst.writes.iter().map(|w| w.1.0).collect();
            println!(
                "  {i:3} {}   ; r{:?} w{:?}{mark}",
                inst.machine.text(native.wave64),
                reads,
                writes
            );
        }
    }
}
