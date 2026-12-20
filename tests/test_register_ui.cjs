// Register notes and regional cue text render escaped, with a rule badge.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const source = fs.readFileSync(path.join(__dirname, '../webapp/static/app.js'), 'utf8');
const elements = new Map();
const document = {
  getElementById(id) {
    if (!elements.has(id)) elements.set(id, {innerHTML: '', style: {}, querySelectorAll: () => [], addEventListener() {}});
    return elements.get(id);
  },
};
const context = vm.createContext({document, setBadge() {}});
vm.runInContext(source.slice(0, source.indexOf('function LangPicker(')) +
  source.slice(source.indexOf('function renderDetect('), source.indexOf('function renderTranslation(')) +
  source.slice(source.indexOf('function renderRegister('), source.indexOf('function vocabularyEvidence(')), context);

assert.equal(vm.runInContext('renderRegister(null)', context), '');
assert.equal(vm.runInContext('renderRegister({notes: []})', context), '');
context.reg = {note: 'Rules <b>', notes: [{form: 'usted', surfaces: ['<i>Usted'], note: 'usted is the formal you: usted habla.'}]};
const html = vm.runInContext('renderRegister(reg)', context);
assert.match(html, /formal \/ informal you/);
assert.match(html, /usted habla/);
assert.match(html, /grammar rule/);
assert.match(html, /&lt;i&gt;Usted/);
assert.doesNotMatch(html, /<i>Usted|<b>/);

context.det = {language: 'es', name: 'Spanish', script: 'Latin', confidence: 0.8, is_mixed: false, dialect: 'es-ES',
  regional_cues: {points_to: ['Spanish (Spain)'], strength: 'moderate'}};
vm.runInContext('renderDetect(det, "es", null)', context);
assert.match(elements.get('detect-card').innerHTML, /regional vocabulary cues: Spanish \(Spain\) \(moderate\)/);
assert.doesNotMatch(elements.get('detect-card').innerHTML, /es-ES/);
console.log('Register notes and regional cue rendering checks passed.');
