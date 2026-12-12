# Reconstruction notes

No source code or trained checkpoint was supplied. Both source PDFs are preserved and hashed. The original paper is underspecified in several implementation details and includes working numerical entries. Those entries are never treated as newly measured results.

## Architecture

One layer, width 128, two 64-dimensional heads, MLP width 512, vocabulary 13, context 11, zero dropout. Token 0 is beginning; tokens 1..9 correspond to row-major squares 0..8; 10/11/12 encode X/O/draw results. Histories stop at the first win or full board. The source's short purported winning example is invalid and is not admitted as training data.

The computation is h0=token+position; h1=h0+attention(LN1(h0)); a=linear_in(LN2(h1)); z=internal_LN(a*softmax(a)); h2=h1+linear_out(z); logits=unembedding(final_LN(h2)). All four LayerNorms are affine, feature-axis, epsilon 1e-5. Attention softmax uses the key axis with future scores set to negative infinity, never zero. SoLU softmax uses all 512 features at each position. Input/output embeddings are untied. All linear projections have biases. Total parameters: 204301, tested directly.

Every linear/embedding weight uses Normal(0,0.02); biases start at zero; LayerNorm scale/bias start at one/zero. These conventional initializations were chosen for reconstruction, not recovered from the original implementation. AdamW excludes all biases and both embeddings from decay; LayerNorm scales are decayed. Learning rate is constant, epsilon 1e-8, no scheduler or clipping. Loss reduction uses the effective batch's total valid tokens.

Sequences are [B], moves, result. Model input contains [B] and moves; shifted targets include the terminal result. Right padding uses token ID 0 only as an explicitly masked storage value, never as an extra vocabulary item. Ignored targets are -100. Padding cannot influence preceding valid positions. No result token leaks into its own prediction.

## Normalization and intervention

The primary causal location is z, after internal LayerNorm, at the last valid position. Output-vector scaling corresponds to columns of `nn.Linear.weight`, despite row-vector mathematical notation. Cached h2 plus delta-z times output weights is an exact suffix computation for this one-layer architecture; final LayerNorm and the residual contribution are retained.

For SoLU u/Z, epsilon-free LayerNorm cancels common positive scaling. With epsilon, normalized output is (u-mean(u))/sqrt(var(u)+epsilon*Z^2) before affine parameters. Changes to a also alter u and its moments. No denominator-only interference explanation or protected terminal subspace is assumed.

## Local execution choices

Native project-local CPython 3.11.18 and stable PyTorch 2.15.0. CPU versus MPS is selected from numerical agreement and sustained timing. The actual MPS deterministic-backward exception was observed locally; MPS runs disable strict deterministic algorithms while retaining explicit seeds. CPU retains strict determinism. Unsupported backend behavior is recorded, not concealed by operation-level CPU fallback.

Eight deterministically sampled legal histories per matched board bound causal discovery cost. This sampling does not replace exhaustive E2 or edited-policy evaluation. Matching coverage and pair IDs are saved; finite-sample causal coverage is a limitation. Code hashes include all Python source and YAML configuration. No Git revision is claimed because the supplied workspace was not a Git repository.
