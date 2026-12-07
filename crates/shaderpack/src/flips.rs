//! Iris's ping-pong flips of full-screen passes and stage boundaries, plus the
//! `texture.<stage>.colortexN` bindings an earlier in-stage flip releases.

use crate::buffers::{BufferId, MAX_COLOR_BUFFERS, canonical_sampler_name};
use crate::programs::{ProgramGroup, ProgramKind};
use crate::properties::{FlipRule, ShaderProperties};
use crate::translate::ProgramTranslation;
use std::collections::{HashMap, HashSet};

/// A full-screen pass as flip planning sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlipPass<'a> {
    /// Program name, e.g. `composite3`; a program's `.csh` stage shares its draw's name.
    pub name: &'a str,
    pub group: ProgramGroup,
    pub kind: ProgramKind,
    /// Bit per colour buffer the pass draws into.
    pub writes: u32,
}

/// Bit per colour buffer each of `passes` (full-screen passes in frame order) flips, as Iris
/// does after the pass: every buffer it writes unless `flip.<program>.<buffer>=false`, plus
/// every `flip.<program>.<buffer>=true`. A program's compute dispatches run before its draw,
/// so its rules apply after the draw. `final` writes the screen and flips nothing.
pub fn pass_flips(passes: &[FlipPass<'_>], rules: &[FlipRule]) -> Vec<u32> {
    let rendered: HashSet<&str> = passes
        .iter()
        .filter(|pass| pass.kind == ProgramKind::Render)
        .map(|pass| pass.name)
        .collect();
    let mut rules_by_program: HashMap<&str, Vec<&FlipRule>> = HashMap::new();
    for rule in rules {
        rules_by_program
            .entry(rule.program.as_str())
            .or_default()
            .push(rule);
    }
    passes
        .iter()
        .map(|pass| {
            if pass.group == ProgramGroup::Final {
                return 0;
            }
            let finishes_pass = pass.kind == ProgramKind::Render || !rendered.contains(&pass.name);
            let mut flip = pass.writes;
            for rule in rules_by_program
                .get(&pass.name)
                .into_iter()
                .flatten()
                .filter(|_| finishes_pass)
            {
                if let Some(BufferId::Color(b)) = BufferId::parse(&rule.buffer)
                    && b < MAX_COLOR_BUFFERS
                {
                    if rule.flip {
                        flip |= 1 << b;
                    } else {
                        flip &= !(1 << b);
                    }
                }
            }
            flip
        })
        .collect()
}

/// Buffers Iris flips once before a texture stage begins.
///
/// The `<stage>_pre` rules are distinct from per-program flips and only `true` entries flip.
pub fn pre_stage_flips(stage: &str, rules: &[FlipRule]) -> u32 {
    rules
        .iter()
        .filter(|rule| rule.program.strip_suffix("_pre") == Some(stage) && rule.flip)
        .filter_map(|rule| match BufferId::parse(&rule.buffer) {
            Some(BufferId::Color(index)) if index < MAX_COLOR_BUFFERS => Some(1 << index),
            _ => None,
        })
        .fold(0, |flips, bit| flips | bit)
}

/// Per pass of `passes`, bit per colour buffer an earlier pass of the same stage flipped,
/// given `flips` from [`pass_flips`] (Iris's `flippedAtLeastOnce`). The buffer's
/// `texture.<stage>` binding no longer replaces `colortexN` or its legacy alias there, so
/// the pass samples the buffer. `prepare`, `deferred` and `composite` each start empty;
/// `final` sees the composite passes' flips.
fn released_overrides(passes: &[FlipPass<'_>], flips: &[u32]) -> Vec<u32> {
    let stage = |group| match group {
        ProgramGroup::Final => ProgramGroup::Composite,
        group => group,
    };
    let mut current = None;
    let mut flipped = 0;
    passes
        .iter()
        .zip(flips)
        .map(|(pass, &flip)| {
            if current != Some(stage(pass.group)) {
                current = Some(stage(pass.group));
                flipped = 0;
            }
            let released = flipped;
            flipped |= flip;
            released
        })
        .collect()
}

/// Whether sampler `name` (`colortexN` or a legacy alias) is a colour buffer in `released`.
pub(crate) fn sampler_released(released: u32, name: &str) -> bool {
    matches!(BufferId::parse(name), Some(BufferId::Color(b)) if b < MAX_COLOR_BUFFERS && released & (1 << b) != 0)
}

/// Whether `group`'s passes run each frame between geometry stages and can flip buffers.
fn full_screen(group: ProgramGroup) -> bool {
    matches!(
        group,
        ProgramGroup::Prepare
            | ProgramGroup::Deferred
            | ProgramGroup::Composite
            | ProgramGroup::Final
    )
}

/// [`released_overrides`] per program of a folder's translations in frame order; zero for
/// disabled or failed programs and outside the full-screen stages.
pub(crate) fn program_releases(programs: &[ProgramTranslation], rules: &[FlipRule]) -> Vec<u32> {
    let passes: Vec<(usize, FlipPass<'_>)> = programs
        .iter()
        .enumerate()
        .filter(|(_, p)| p.enabled && full_screen(p.program.group))
        .filter_map(|(index, p)| {
            let writes = p
                .reflection
                .as_ref()?
                .color_outputs
                .iter()
                .filter_map(|o| o.buffer)
                .filter(|&b| b < MAX_COLOR_BUFFERS)
                .fold(0, |mask, b| mask | (1 << b));
            Some((
                index,
                FlipPass {
                    name: &p.program.name,
                    group: p.program.group,
                    kind: p.program.kind,
                    writes,
                },
            ))
        })
        .collect();
    let list: Vec<FlipPass<'_>> = passes.iter().map(|(_, pass)| *pass).collect();
    let released = released_overrides(&list, &pass_flips(&list, rules));
    let mut out = vec![0; programs.len()];
    for ((index, _), released) in passes.iter().zip(released) {
        out[*index] = released;
    }
    out
}

/// Whether `program` samples a name whose stage binding `released` cancels, so its
/// translation must read that name through the buffer's sampler class instead.
pub(crate) fn samples_released_override(
    program: &ProgramTranslation,
    released: u32,
    properties: &ShaderProperties,
) -> bool {
    let stage = program.program.group.texture_stage();
    program.reflection.as_ref().is_some_and(|reflection| {
        reflection.textures.iter().any(|texture| {
            let name = canonical_sampler_name(&texture.name);
            properties.custom_textures.iter().any(|custom| {
                custom.stage == stage
                    && custom.released_by(released)
                    && canonical_sampler_name(custom.uniform()) == name
            })
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flip(program: &str, buffer: &str, flip: bool) -> FlipRule {
        FlipRule {
            program: program.to_owned(),
            buffer: buffer.to_owned(),
            flip,
        }
    }

    #[test]
    fn stage_pre_flips_only_apply_true_color_buffer_rules() {
        let rules = [
            flip("prepare_pre", "colortex2", true),
            flip("prepare_pre", "gaux2", false),
            flip("prepare_pre", "shadowcolor0", true),
            flip("deferred_pre", "colortex3", true),
        ];

        assert_eq!(pre_stage_flips("prepare", &rules), 1 << 2);
        assert_eq!(pre_stage_flips("deferred", &rules), 1 << 3);
        assert_eq!(pre_stage_flips("composite", &rules), 0);
    }
}
