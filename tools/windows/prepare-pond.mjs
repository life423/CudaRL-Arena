// Stage an isolated Godot project from the selected source tree. No compilation,
// training, or changes to the selected checkout. Run with --check for a dry run.
import { existsSync, readFileSync, mkdirSync, writeFileSync, copyFileSync } from 'node:fs';
import { join, resolve, dirname } from 'node:path';
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import assert from 'node:assert/strict';

const [source, receipt, output] = process.argv.slice(2);
assert(source && receipt && output, 'Expected source checkout, approved input JSON, and new staging path or --check');
const lock = JSON.parse(readFileSync(receipt, 'utf8').replace(/^\uFEFF/, ''));
const git = (...args) => execFileSync('git', ['-C', source, ...args], {encoding:'utf8'}).trim();
assert.match(lock.commit, /^[0-9a-f]{40}$/);
assert.equal(git('rev-parse','HEAD'), lock.commit, 'Different application revision');
assert.equal(git('status','--porcelain','--untracked-files=no','--','tools','src','flexible-tail-preview','assets'), '', 'Modified application inputs');
assert.match(lock.sessionFormat, /^[a-z0-9_-]{1,64}$/);
assert.match(lock.formatMarker, /^[a-z0-9 ,._-]{1,100}$/i);
const base = 'flexible-tail-preview';
const swim = 'tools/pond-whole-pond/godot-preview';
const food = 'tools/pond-food/godot';
const starts = 'assets/research-evidence/pond-flexible-tail-three-depth-exploration-v1/qualification/fixtures';
const files = new Map();
function fromRepo(path) {
  git('ls-files','--error-unmatch','--',path);
  return join(source,path);
}
function text(path) {
  return readFileSync(fromRepo(path),'utf8').replaceAll('\r\n','\n');
}
function replaceOnce(input, needle, replacement) {
  assert.equal(input.split(needle).length,2,'Recheck export adapter for '+needle);
  return input.replace(needle, () => replacement);
}
for (const name of ['habitat.json','pond_bed.gdshader','pond_surface.gdshader','pond_landscape.gd',
  'swim_recording.gd','addons/flexible_tail_live/flexible_tail_live.gdextension']) {
  files.set('project/'+name,fromRepo(base+'/'+name));
}
for (const name of ['bank_graph.gd','pond_locator.gd','thinking_bars.gd']) {
  files.set('project/'+name,fromRepo(swim+'/'+name));
}
files.set('project/progress_graph.gd',fromRepo(food+'/progress_graph.gd'));
const data = {
  'live_data/fitted-gait.bin': fromRepo(base+'/live_data/fitted-gait.bin'),
  'live_data/straight-evaluation-starts.bin': fromRepo(base+'/live_data/straight-evaluation-starts.bin'),
  'food_learner/starts-72.bin': fromRepo(starts+'/shore-72.bin'),
  'food_learner/starts-75.bin': fromRepo(starts+'/shore-75.bin')
};
for (const name of ['live_data/chooser.bin','live_data/motor.bin','food_learner/base-state.bin','food_learner/danger-base.bin']) {
  const file = lock.inputs[name].path;
  if (file.startsWith('preview-')) {
    data[name] = fromRepo(swim+'/live_data/'+file);
  } else {
    data[name] = resolve(process.env.POND_CP2_INPUTS || dirname(receipt),file);
  }
}
const hashes = {};
for (const [name,path] of Object.entries(data)) {
  const hash = createHash('sha256').update(readFileSync(path)).digest('hex');
  assert.equal(hash, lock.inputs[name].sha256.toLowerCase(), 'Unexpected bytes for '+name);
  files.set('payload/'+name,path);
  hashes[name] = hash;
}
const manifest = {
  schema:1, active_motor_file:'motor.bin', active_motor_label:lock.motor,
  active_chooser_file:'chooser.bin', food_base_chooser_file:'chooser.bin',
  active_chooser_label:lock.chooser, files:hashes
};
for(const label of [lock.motor,lock.chooser]) assert.match(label,/^[a-z0-9 ._-]{1,64}$/i);

const config = text(swim+'/project.godot');
const scene = replaceOnce(text(swim+'/flexible_tail_preview.tscn'),'res://flexible_tail_preview.gd','res://pond_app.gd');
const parent = replaceOnce(text(swim+'/flexible_tail_preview.gd'),'const LIVE_DATA := "res://live_data/"',
  'var LIVE_DATA := OS.get_executable_path().get_base_dir().path_join("live_data/")');
let app = text(food+'/pond_app.gd');
for(const item of ['Continue my creature','Start fresh','func _archive_run()', 'func _latest_session()']) {
  assert(app.includes(item),'Selected app lacks session support: '+item);
}
// Compatibility changes use a new namespace, keeping older sessions intact.
app = replaceOnce(app,'const LEARNER_DIR := "res://food_learner/"',
  'var LEARNER_DIR := OS.get_executable_path().get_base_dir().path_join("food_learner/")');
for (const sub of ['run','sessions']) {
  app = replaceOnce(app,'"res://food_learner/'+sub+'/"','"user://learning/'+lock.sessionFormat+'/'+sub+'/"');
}
const mkdir = 'DirAccess.make_dir_recursive_absolute(ProjectSettings.globalize_path(RUN_DIR))';
app = replaceOnce(app,mkdir,[
  'DirAccess.make_dir_recursive_absolute(ProjectSettings.globalize_path(SESSIONS_DIR))',
  'var marker := RUN_DIR + "format.txt"',
  'var folder := ProjectSettings.globalize_path(RUN_DIR).trim_suffix("/")',
  'var expected := "'+lock.formatMarker+'"',
  'if DirAccess.dir_exists_absolute(folder):',
  '\tvar current := FileAccess.get_file_as_string(marker).strip_edges() if FileAccess.file_exists(marker) else ""',
  '\tif current != expected:',
  '\t\tvar backup := folder + "-before-" + str(Time.get_unix_time_from_system())',
  '\t\tif DirAccess.rename_absolute(folder, backup) != OK:',
  '\t\t\tOS.alert("Cannot set aside an incompatible session. Close other copies of Tadpole Pond and try again.")',
  '\t\t\tget_tree().quit(1)',
  '\t\t\treturn',
  mkdir,
  'if not FileAccess.file_exists(marker):',
  '\tvar file := FileAccess.open(marker, FileAccess.WRITE)',
  '\tif file:',
  '\t\tfile.store_line(expected)',
  '\t\tfile.close()'
].join('\n\t'));
// Export-only UI adapter. The learner is a separate process. Do not link CUDA
// into the CPU bridge or start the learner on app launch.
app = replaceOnce(app, 'func _start_learner() -> void:', `var learner_error := ""

func _learning_unavailable(message: String) -> void:
	learner_pid = -1
	learner_error = message
	learning_enabled = false
	learn_toggle.set_pressed_no_signal(false)
	_toast(message)

func _start_learner() -> void:
	learner_error = ""`);
app = replaceOnce(app, '_toast("Could not start the GPU learner")',
  '_learning_unavailable("Could not open the learner. Check the installation.")');
app = replaceOnce(app, 'func _poll_learner() -> void:', `func _poll_learner() -> void:
	if learner_pid > 0 and not OS.is_process_running(learner_pid):
		_learning_unavailable("Learning stopped. Check your NVIDIA GPU and driver. Swim is still available.")`);
app = replaceOnce(app, 'if status.is_empty():', `if not learner_error.is_empty():
		lines.append(learner_error)
	elif status.is_empty():`);
const generated = {
  'project/project.godot': config.replace(/^config\/name=.*$/m,
    'config/name="Tadpole Pond · Swim & Feed"\nconfig/use_custom_user_dir=true\nconfig/custom_user_dir_name="CudaRL/Tadpole Pond"'),
  'project/flexible_tail_preview.tscn': scene,
  'project/flexible_tail_preview.gd': parent,
  'project/pond_app.gd': app,
  'payload/live_data/exploration-deployment.json': JSON.stringify(manifest,null,2)+'\n'
};
assert(generated['project/project.godot'].includes('config/custom_user_dir_name='));
if (output !== '--check') {
  assert(!existsSync(output),'Use a new staging folder');
  for(const [name,path] of files) {
    mkdirSync(dirname(join(output,name)),{recursive:true});
    copyFileSync(path,join(output,name));
  }
  for(const [name,contents] of Object.entries(generated)) writeFileSync(join(output,name), contents);
  copyFileSync(new URL('./export_presets.cfg',import.meta.url),join(output,'project/export_presets.cfg'));
}
console.log('Verified application revision and eight pinned model / fixture files.');
