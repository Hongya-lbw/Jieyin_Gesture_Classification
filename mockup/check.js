// 只做语法编译校验，不执行任何 DOM 代码
const fs = require('fs');
const vm = require('vm');

const htmlPath = process.argv[2];
const html = fs.readFileSync(htmlPath, 'utf8');

// 1) 提取 script 块并用 vm.Script 编译（不执行）
const m = html.match(/<script>([\s\S]*?)<\/script>/);
if (!m) { console.error('FAIL: no <script> block'); process.exit(1); }

try {
  new vm.Script(m[1], { filename: 'embedded.js' });
  console.log('JS syntax: OK (' + m[1].split('\n').length + ' lines)');
} catch (e) {
  console.error('JS syntax: FAIL ->', e.message);
  process.exit(1);
}

// 2) 结构校验
const checks = [];
const pairs = [['div', /<div[\s>]/g, /<\/div>/g], ['section', /<section[\s>]/g, /<\/section>/g],
               ['svg', /<svg[\s>]/g, /<\/svg>/g], ['table', /<table[\s>]/g, /<\/table>/g],
               ['header', /<header[\s>]/g, /<\/header>/g], ['footer', /<footer[\s>]/g, /<\/footer>/g]];
for (const [name, reO, reC] of pairs) {
  const o = (html.match(reO) || []).length, c = (html.match(reC) || []).length;
  checks.push([name, o, c, o === c]);
}

// 3) 关键缺陷扫描
const bad = [];
if (/url\(#glow\)/.test(html) && !/<filter id="glow"/.test(html)) bad.push('#glow 引用缺失定义');
const ids = [...html.matchAll(/id="([^"]+)"/g)].map(x => x[1]);
const dup = ids.filter((v, i) => ids.indexOf(v) !== i);
if (dup.length) bad.push('重复 id: ' + [...new Set(dup)].join(','));
for (const id of ['bones','joints','miniBones','miniJoints','ringArc','sealGrid','cmTable','probs','recall']) {
  if (!ids.includes(id)) bad.push('缺少必需 id: ' + id);
}
// 不允许在 SVG presentation 属性里用 var()
const varAttr = (html.match(/(?:stroke|fill|filter)="var\(/g) || []).length;
if (varAttr) bad.push('SVG 属性里使用了 var() 共 ' + varAttr + ' 处');

// 4) 离线自检：不允许外部资源
const ext = (html.match(/(?:src|href)="(https?:)?\/\//g) || []).length;
if (ext) bad.push('存在外部资源引用 ' + ext + ' 处（破坏离线可用）');

console.log('\n结构平衡检查:');
for (const [n, o, c, ok] of checks) console.log('  ' + n.padEnd(9) + 'open=' + String(o).padEnd(4) + 'close=' + String(c).padEnd(4) + (ok ? 'OK' : 'MISMATCH'));
console.log('\n中文字符数: ' + (html.match(/[\u4e00-\u9fa5]/g) || []).length);
console.log('文件大小: ' + (Buffer.byteLength(html) / 1024).toFixed(1) + ' KB');

if (bad.length) { console.log('\n❌ 发现问题:'); bad.forEach(b => console.log('  - ' + b)); process.exit(1); }
console.log('\n✅ 全部检查通过');
