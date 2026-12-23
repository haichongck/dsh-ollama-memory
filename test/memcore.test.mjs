import test from 'node:test';
import assert from 'node:assert/strict';
import {
  queryTerms,
  lexicalScore,
  backgroundStats,
  vectorZ,
  rankCandidates,
} from '../memcore.js';

const baseRow = {
  id: 1,
  content: 'sample',
  tags: '',
  kind: 'note',
  createdAt: '2026-01-01 00:00:00',
  hits: 0,
  stale: false,
};

test('queryTerms removes stopwords and preserves identifiers', () => {
  assert.deepEqual(queryTerms('PR 249 收录进度'), ['pr', '249', '收录', '录进', '进度']);
  assert.deepEqual(queryTerms('how to bake sourdough bread'), ['bake', 'sourdough', 'bread']);
  const weather = queryTerms('今天天气怎么样');
  assert.ok(!weather.includes('怎么'));
  assert.ok(!weather.includes('么样'));
  assert.ok(weather.includes('今天'));
  assert.ok(weather.includes('天气'));
});

test('lexicalScore uses ASCII word boundaries and weights tags', () => {
  assert.equal(lexicalScore(['cat'], 'category', ''), 0);
  assert.equal(lexicalScore(['cat'], 'a cat sat', ''), 1);
  assert.equal(lexicalScore(['foo', 'bar'], 'foo x', ''), 0.5);
  assert.ok(lexicalScore(['foo', 'bar'], 'x', 'bar') > 0.5);
});

test('backgroundStats and vectorZ are finite and deterministic', () => {
  const stats = backgroundStats([]);
  assert.equal(stats.count, 0);
  assert.ok(Number.isFinite(stats.mean) && Number.isFinite(stats.std));
  assert.ok(Math.abs(vectorZ(0.4, { mean: 0.3, std: 0.1 }) - 1) < 1e-12);
});

test('rankCandidates abstains on unrelated low-similarity queries', () => {
  const stats = { mean: 0.4, std: 0.1, count: 100 };
  const result = rankCandidates([
    { ...baseRow, id: 1, content: '完全无关内容', similarity: 0.43 },
    { ...baseRow, id: 2, content: '另一条无关内容', similarity: 0.42 },
  ], { terms: ['火星', '轨道'], stats });
  assert.equal(result.mode, 'abstain');
  assert.deepEqual(result.items, []);
});

test('rankCandidates keeps lexical anchors ahead of vector-only candidates', () => {
  const stats = { mean: 0.4, std: 0.1, count: 100 };
  const result = rankCandidates([
    { ...baseRow, id: 1, content: 'PR 249 已收录', similarity: 0.42 },
    { ...baseRow, id: 2, content: '完全无关内容', similarity: 0.85 },
  ], { terms: ['pr', '249'], stats });
  assert.equal(result.mode, 'lexical');
  assert.equal(result.items[0].id, 1);
  assert.equal(result.items[0].matchedBy, 'lexical');
  assert.equal(result.items[1].matchedBy, 'vector');
});

test('rankCandidates returns a high-confidence vector-only match', () => {
  const stats = { mean: 0.4, std: 0.1, count: 100 };
  const result = rankCandidates([
    { ...baseRow, id: 1, content: 'semantic paraphrase', similarity: 0.8 },
    { ...baseRow, id: 2, content: 'unrelated', similarity: 0.45 },
  ], { terms: ['量子'], stats });
  assert.equal(result.mode, 'vector');
  assert.equal(result.items[0].id, 1);
  assert.equal(result.items[0].matchedBy, 'vector');
});

test('rankCandidates rejects ambiguous vector top candidates without a margin', () => {
  const stats = { mean: 0.4, std: 0.1, count: 100 };
  const result = rankCandidates([
    { ...baseRow, id: 1, content: 'a', similarity: 0.8 },
    { ...baseRow, id: 2, content: 'b', similarity: 0.79 },
  ], { terms: ['量子'], stats });
  assert.equal(result.mode, 'abstain');
  assert.deepEqual(result.items, []);
});

test('rankCandidates requires lexical coverage minimum', () => {
  const stats = { mean: 0.4, std: 0.1, count: 100 };
  const weak = rankCandidates([
    { ...baseRow, id: 1, content: 'foo only', similarity: 0.43 },
    { ...baseRow, id: 2, content: 'other', similarity: 0.42 },
  ], { terms: ['foo', 'bar', 'baz'], stats, lexicalMinScore: 0.4 });
  assert.equal(weak.mode, 'abstain');
  const strong = rankCandidates([
    { ...baseRow, id: 1, content: 'foo bar', similarity: 0.42 },
    { ...baseRow, id: 2, content: 'other', similarity: 0.43 },
  ], { terms: ['foo', 'bar'], stats, lexicalMinScore: 0.4 });
  assert.equal(strong.mode, 'lexical');
  assert.equal(strong.items[0].id, 1);
});
