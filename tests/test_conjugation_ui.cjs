// Conjugation table rendering: new tenses, person labels and low-confidence marks.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const source = fs.readFileSync(path.join(__dirname, '../webapp/static/app.js'), 'utf8');
const context = vm.createContext({document: {getElementById: () => ({})}});
vm.runInContext(source.slice(0, source.indexOf('function LangPicker(')) +
  source.slice(source.indexOf('function renderConjugationTable('), source.indexOf('// ── Render: grammar notes')), context);
context.d = JSON.parse(fs.readFileSync(path.join(__dirname, 'fixtures/conjugation_predicted.json'), 'utf8'));
const html = vm.runInContext('renderConjugationTable(d)', context);
assert.match(html, /él\/ella\/usted/);
assert.match(html, /ellos\/ellas\/ustedes/);
assert.match(html, /vosotros<sup>Spain<\/sup>/);
assert.match(html, /used mainly in Spain/);
assert.match(html, /perfecto simple/);
assert.match(html, /Imperfect subjunctive \(-ra \/ -se\)/);
assert.match(html, /adquiriera.* \/ adquiriese/);
assert.match(html, /Negative: no \+ present subjunctive/);
assert.match(html, /Compound tenses: haber \+ <b>adquirido<\/b>/);
assert.match(html, /<td class="cp-form">habré<\/td>/);
assert.match(html, /class="cp-low"/);
assert.match(html, /adquirir&lt;b&gt;/);
assert.doesNotMatch(html, /adquirir<b>/);
console.log('Conjugation rendering checks passed.');
