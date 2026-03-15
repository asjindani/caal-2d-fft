# fft_1d.s
# 1D Scalar FFT in RISC-V Assembly — Milestone 2
# Implements: mysin, mycos, generate_twiddle_factors,
#             reverse_bits, bit_reverse_array,
#             butterfly_iterative, fft_1d_iterative,
#             butterfly_recursive_helper, butterfly_recursive,
#             fft_1d_recursive
#
# Build:  riscv64-linux-gnu-gcc -o fft fft_1d.s -lm -static
# Run:    qemu-riscv64 ./fft

    .section .data
    .balign 4

input_r_8:  .float  1.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, 1.0
input_i_8:  .float  0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

input_r_16: .float  1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0
            .float  0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0
input_i_16: .float  0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            .float  0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

input_r_32: .float  1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0
            .float  8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0
            .float  1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0
            .float  8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0
input_i_32: .float  0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            .float  0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            .float  0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            .float  0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    .section .rodata
    .balign 4
const_pi:      .float  3.14159265358979
const_2pi:     .float  6.28318530717959
const_epsilon: .float  0.001
const_1f:      .float  1.0

    .balign 1
fmt_sep:      .string "\n================================================\n"
fmt_test_hdr: .string "TESTING N = %d\n"
fmt_raw_hdr:  .string "\n  [Raw Input]\n"
fmt_br_hdr:   .string "\n  [After Bit-Reversal]\n"
fmt_iter_hdr: .string "\n  [Iterative FFT Output]\n"
fmt_rec_hdr:  .string "\n  [Recursive FFT Output]\n"
fmt_cyc_i:    .string "  Iterative clock cycles : %lu\n"
fmt_cyc_r:    .string "  Recursive  clock cycles: %lu\n"
fmt_stk_i:    .string "  Iterative max stack    : 368 bytes\n"
fmt_stk_r:    .string "  Recursive  max stack   : %d bytes\n"
fmt_bin:      .string "    [%2d]: %9.4f + %9.4fi\n"

    .section .bss
    .balign 4
xr_iter: .space 128
xi_iter: .space 128
xr_rec:  .space 128
xi_rec:  .space 128
tw_real: .space 64
tw_imag: .space 64

    .section .text
    .globl main

# -----------------------------------------------------------------
# log2_int
# in: a0 = n    out: a0 = floor(log2(n))
# -----------------------------------------------------------------
log2_int:
    li   a1, 0
.Ll2_lp:
    li   t0, 1
    ble  a0, t0, .Ll2_dn
    srli a0, a0, 1
    addi a1, a1, 1
    j    .Ll2_lp
.Ll2_dn:
    mv   a0, a1
    ret

# -----------------------------------------------------------------
# mysin
# in: fa0 = x (float)    out: fa0 = sin(x)
# Approximates sin(x) via Taylor series after normalising to [-pi, pi]
# -----------------------------------------------------------------
mysin:
    addi sp, sp, -64
    sd   ra, 56(sp);  sd   s0, 48(sp)
    fsw  fs0, 44(sp); fsw  fs1, 40(sp)
    fsw  fs2, 36(sp); fsw  fs3, 32(sp)
    fsw  fs4, 28(sp)

    la   t0, const_epsilon; flw fs4, 0(t0)
    la   t0, const_2pi;     flw ft0, 0(t0)
    la   t0, const_pi;      flw ft1, 0(t0)

    fdiv.s   ft2, fa0, ft0
    fcvt.w.s t0, ft2, rdn
    fcvt.s.w ft3, t0
    fmul.s   ft3, ft3, ft0
    fsub.s   fa0, fa0, ft3

    flt.s  t0, ft1, fa0
    beqz   t0, .Lsn_c
    la     t1, const_2pi
    flw    ft0, 0(t1)
    fsub.s fa0, fa0, ft0
.Lsn_c:
    la     t0, const_pi;  flw ft1, 0(t0)
    fneg.s ft2, ft1
    la     t0, const_2pi; flw ft0, 0(t0)
    flt.s  t0, fa0, ft2
    beqz   t0, .Lsn_s
    fadd.s fa0, fa0, ft0
.Lsn_s:
    fmv.s  fs0, fa0
    fmul.s fs3, fs0, fs0
    fmv.s  fs1, fs0
    fmv.s  fs2, fs0
    li     s0, 1
.Lsn_lp:
    fabs.s ft0, fs1
    flt.s  t0, fs4, ft0
    beqz   t0, .Lsn_ex
    li     t1, 100
    bgt    s0, t1, .Lsn_ex
    slli   t0, s0, 1
    addi   t1, t0, 1
    mul    t2, t0, t1
    fcvt.s.w ft0, t2
    fneg.s   ft1, fs3
    fdiv.s   ft2, ft1, ft0
    fmul.s   fs1, fs1, ft2
    fadd.s   fs2, fs2, fs1
    addi   s0, s0, 1
    j      .Lsn_lp
.Lsn_ex:
    fmv.s fa0, fs2
    flw  fs4, 28(sp); flw  fs3, 32(sp); flw  fs2, 36(sp)
    flw  fs1, 40(sp); flw  fs0, 44(sp)
    ld   s0, 48(sp);  ld   ra, 56(sp)
    addi sp, sp, 64
    ret

# -----------------------------------------------------------------
# mycos
# in: fa0 = x (float)    out: fa0 = cos(x)
# Approximates cos(x) via Taylor series after normalising to [-pi, pi]
# -----------------------------------------------------------------
mycos:
    addi sp, sp, -64
    sd   ra, 56(sp);  sd   s0, 48(sp)
    fsw  fs0, 44(sp); fsw  fs1, 40(sp)
    fsw  fs2, 36(sp); fsw  fs3, 32(sp)
    fsw  fs4, 28(sp)

    la   t0, const_epsilon; flw fs4, 0(t0)
    la   t0, const_2pi;     flw ft0, 0(t0)
    la   t0, const_pi;      flw ft1, 0(t0)

    fdiv.s   ft2, fa0, ft0
    fcvt.w.s t0, ft2, rdn
    fcvt.s.w ft3, t0
    fmul.s   ft3, ft3, ft0
    fsub.s   fa0, fa0, ft3

    flt.s  t0, ft1, fa0
    beqz   t0, .Lcs_c
    la     t1, const_2pi
    flw    ft0, 0(t1)
    fsub.s fa0, fa0, ft0
.Lcs_c:
    la     t0, const_pi;  flw ft1, 0(t0)
    fneg.s ft2, ft1
    la     t0, const_2pi; flw ft0, 0(t0)
    flt.s  t0, fa0, ft2
    beqz   t0, .Lcs_s
    fadd.s fa0, fa0, ft0
.Lcs_s:
    fmv.s  fs0, fa0
    fmul.s fs3, fs0, fs0
    la     t0, const_1f
    flw    fs1, 0(t0)
    flw    fs2, 0(t0)
    li     s0, 1
.Lcs_lp:
    fabs.s ft0, fs1
    flt.s  t0, fs4, ft0
    beqz   t0, .Lcs_ex
    li     t1, 100
    bgt    s0, t1, .Lcs_ex
    slli   t0, s0, 1
    addi   t1, t0, -1
    mul    t2, t1, t0
    fcvt.s.w ft0, t2
    fneg.s   ft1, fs3
    fdiv.s   ft2, ft1, ft0
    fmul.s   fs1, fs1, ft2
    fadd.s   fs2, fs2, fs1
    addi   s0, s0, 1
    j      .Lcs_lp
.Lcs_ex:
    fmv.s fa0, fs2
    flw  fs4, 28(sp); flw  fs3, 32(sp); flw  fs2, 36(sp)
    flw  fs1, 40(sp); flw  fs0, 44(sp)
    ld   s0, 48(sp);  ld   ra, 56(sp)
    addi sp, sp, 64
    ret

# -----------------------------------------------------------------
# generate_twiddle_factors
# in: a0 = real*, a1 = imag*, a2 = n
# Computes W[k] = e^{-j2*pi*k/n} for k = 0..n/2-1
# Uses iterative complex multiply to avoid repeated trig calls
# -----------------------------------------------------------------
generate_twiddle_factors:
    addi sp, sp, -80
    sd   ra, 72(sp); sd   s0, 64(sp); sd   s1, 56(sp)
    sd   s2, 48(sp); sd   s3, 40(sp); sd   s4, 32(sp)
    fsw  fs0, 28(sp); fsw  fs1, 24(sp)
    fsw  fs2, 20(sp); fsw  fs3, 16(sp)

    mv   s0, a0
    mv   s1, a1
    mv   s2, a2
    srli s3, s2, 1

    la   t0, const_1f
    flw  ft0, 0(t0)
    fsw  ft0, 0(s0)
    fmv.w.x ft1, zero
    fsw  ft1, 0(s1)

    la       t0, const_2pi
    flw      ft0, 0(t0)
    fcvt.s.w ft1, s2
    fdiv.s   ft0, ft0, ft1
    fneg.s   ft0, ft0
    fsw      ft0, 8(sp)

    fmv.s fa0, ft0
    call  mycos
    fmv.s fs0, fa0

    flw   fa0, 8(sp)
    call  mysin
    fmv.s fs1, fa0

    la   t0, const_1f
    flw  fs2, 0(t0)
    fmv.w.x ft0, zero
    fmv.s   fs3, ft0
    li   s4, 1
.Lgt_lp:
    bge  s4, s3, .Lgt_dn
    fmul.s ft0, fs2, fs0
    fmul.s ft1, fs3, fs1
    fsub.s ft2, ft0, ft1
    fmul.s ft0, fs2, fs1
    fmul.s ft1, fs3, fs0
    fadd.s ft3, ft0, ft1
    slli   t0, s4, 2
    add    t1, s0, t0; fsw ft2, 0(t1)
    add    t1, s1, t0; fsw ft3, 0(t1)
    fmv.s  fs2, ft2
    fmv.s  fs3, ft3
    addi   s4, s4, 1
    j      .Lgt_lp
.Lgt_dn:
    flw  fs3, 16(sp); flw  fs2, 20(sp)
    flw  fs1, 24(sp); flw  fs0, 28(sp)
    ld   s4, 32(sp);  ld   s3, 40(sp)
    ld   s2, 48(sp);  ld   s1, 56(sp)
    ld   s0, 64(sp);  ld   ra, 72(sp)
    addi sp, sp, 80
    ret

# -----------------------------------------------------------------
# reverse_bits
# in: a0 = x, a1 = log_n    out: a0 = bit-reversed x
# -----------------------------------------------------------------
reverse_bits:
    li   t0, 0
.Lrb_lp:
    beqz a1, .Lrb_dn
    andi t1, a0, 1
    slli t0, t0, 1
    or   t0, t0, t1
    srli a0, a0, 1
    addi a1, a1, -1
    j    .Lrb_lp
.Lrb_dn:
    mv   a0, t0
    ret

# -----------------------------------------------------------------
# bit_reverse_array
# in: a0 = xr*, a1 = xi*, a2 = n
# Reorders both arrays in-place using bit-reversed index permutation
# -----------------------------------------------------------------
bit_reverse_array:
    addi sp, sp, -64
    sd   ra, 56(sp); sd   s0, 48(sp); sd   s1, 40(sp)
    sd   s2, 32(sp); sd   s3, 24(sp); sd   s4, 16(sp)
    sd   s5, 8(sp)

    mv   s0, a0
    mv   s1, a1
    mv   s2, a2

    mv   a0, s2
    call log2_int
    mv   s3, a0

    li   s4, 0
.Lb_lp:
    bge  s4, s2, .Lb_dn
    mv   a0, s4
    mv   a1, s3
    call reverse_bits
    mv   s5, a0

    bge  s4, s5, .Lb_nx
    slli t0, s4, 2
    slli t1, s5, 2
    add  t2, s0, t0; add t3, s0, t1
    flw  ft0, 0(t2); flw ft1, 0(t3)
    fsw  ft1, 0(t2); fsw ft0, 0(t3)
    add  t2, s1, t0; add t3, s1, t1
    flw  ft0, 0(t2); flw ft1, 0(t3)
    fsw  ft1, 0(t2); fsw ft0, 0(t3)
.Lb_nx:
    addi s4, s4, 1
    j    .Lb_lp
.Lb_dn:
    ld   s5, 8(sp);  ld   s4, 16(sp); ld   s3, 24(sp)
    ld   s2, 32(sp); ld   s1, 40(sp); ld   s0, 48(sp)
    ld   ra, 56(sp)
    addi sp, sp, 64
    ret

# -----------------------------------------------------------------
# butterfly_iterative
# in: a0=xr*, a1=xi*, a2=wr*, a3=wi*, a4=n
# Performs in-place iterative Cooley-Tukey butterfly
# -----------------------------------------------------------------
butterfly_iterative:
    addi sp, sp, -112
    sd   ra, 104(sp); sd   s0, 96(sp);  sd   s1, 88(sp)
    sd   s2, 80(sp);  sd   s3, 72(sp);  sd   s4, 64(sp)
    sd   s5, 56(sp);  sd   s6, 48(sp);  sd   s7, 40(sp)
    sd   s8, 32(sp);  sd   s9, 24(sp);  sd   s10, 16(sp)
    sd   s11, 8(sp)

    mv   s0, a0; mv s1, a1; mv s2, a2; mv s3, a3; mv s4, a4
    li   s5, 2
.Li_out:
    bgt  s5, s4, .Li_dn
    srli s6, s5, 1
    li   s7, 0
.Li_mid:
    bge  s7, s4, .Li_onx
    li   s8, 0
.Li_in:
    bge  s8, s6, .Li_mnx
    add  s9,  s7, s8
    add  s10, s9, s6
    mul  t0, s8, s4
    div  s11, t0, s5
    slli t0, s11, 2
    add  t1, s2, t0; flw ft0, 0(t1)
    add  t1, s3, t0; flw ft1, 0(t1)
    slli t0, s10, 2
    add  t1, s0, t0; flw ft2, 0(t1)
    add  t1, s1, t0; flw ft3, 0(t1)
    fmul.s ft4, ft0, ft2
    fmul.s ft5, ft1, ft3
    fsub.s ft4, ft4, ft5
    fmul.s ft5, ft0, ft3
    fmul.s ft6, ft1, ft2
    fadd.s ft5, ft5, ft6
    slli   t0, s9, 2
    add    t1, s0, t0; add t2, s1, t0
    flw    ft6, 0(t1); flw ft7, 0(t2)
    fadd.s ft8, ft6, ft4; fsw ft8, 0(t1)
    fadd.s ft9, ft7, ft5; fsw ft9, 0(t2)
    slli   t0, s10, 2
    add    t1, s0, t0; add t2, s1, t0
    fsub.s ft8, ft6, ft4; fsw ft8, 0(t1)
    fsub.s ft9, ft7, ft5; fsw ft9, 0(t2)
    addi   s8, s8, 1
    j      .Li_in
.Li_mnx:
    add  s7, s7, s5; j .Li_mid
.Li_onx:
    slli s5, s5, 1;  j .Li_out
.Li_dn:
    ld   s11, 8(sp); ld   s10, 16(sp); ld   s9, 24(sp)
    ld   s8, 32(sp); ld   s7, 40(sp);  ld   s6, 48(sp)
    ld   s5, 56(sp); ld   s4, 64(sp);  ld   s3, 72(sp)
    ld   s2, 80(sp); ld   s1, 88(sp);  ld   s0, 96(sp)
    ld   ra, 104(sp)
    addi sp, sp, 112
    ret

# -----------------------------------------------------------------
# fft_1d_iterative
# in: a0=xr*, a1=xi*, a2=wr*, a3=wi*, a4=n
# Wrapper: bit-reverse then iterative butterfly
# -----------------------------------------------------------------
fft_1d_iterative:
    addi sp, sp, -64
    sd   ra, 56(sp); sd   s0, 48(sp); sd   s1, 40(sp)
    sd   s2, 32(sp); sd   s3, 24(sp); sd   s4, 16(sp)

    mv   s0, a0; mv s1, a1; mv s2, a2; mv s3, a3; mv s4, a4

    mv   a0, s0; mv a1, s1; mv a2, s4
    call bit_reverse_array

    mv   a0, s0; mv a1, s1; mv a2, s2; mv a3, s3; mv a4, s4
    call butterfly_iterative

    ld   s4, 16(sp); ld   s3, 24(sp); ld   s2, 32(sp)
    ld   s1, 40(sp); ld   s0, 48(sp); ld   ra, 56(sp)
    addi sp, sp, 64
    ret

# -----------------------------------------------------------------
# butterfly_recursive_helper
# in: a0=xr*, a1=xi*, a2=wr*, a3=wi*, a4=n (current), a5=N_orig
# Divide-and-conquer recursive butterfly
# -----------------------------------------------------------------
butterfly_recursive_helper:
    addi sp, sp, -96
    sd   ra, 88(sp); sd   s0, 80(sp); sd   s1, 72(sp)
    sd   s2, 64(sp); sd   s3, 56(sp); sd   s4, 48(sp)
    sd   s5, 40(sp); sd   s6, 32(sp); sd   s7, 24(sp)
    sd   s8, 16(sp)

    mv   s0, a0; mv s1, a1; mv s2, a2
    mv   s3, a3; mv s4, a4; mv s5, a5

    li   t0, 1
    ble  s4, t0, .Lrh_dn
    srli s6, s4, 1

    mv   a0, s0; mv a1, s1; mv a2, s2
    mv   a3, s3; mv a4, s6; mv a5, s5
    call butterfly_recursive_helper

    slli t0, s6, 2
    add  a0, s0, t0; add a1, s1, t0
    mv   a2, s2; mv a3, s3; mv a4, s6; mv a5, s5
    call butterfly_recursive_helper

    li   s7, 0
.Lrh_lp:
    bge  s7, s6, .Lrh_dn
    div  t0, s5, s4
    mul  s8, s7, t0
    slli t0, s8, 2
    add  t1, s2, t0; flw ft0, 0(t1)
    add  t1, s3, t0; flw ft1, 0(t1)
    add  t0, s7, s6
    slli t0, t0, 2
    add  t1, s0, t0; flw ft2, 0(t1)
    add  t1, s1, t0; flw ft3, 0(t1)
    fmul.s ft4, ft0, ft2
    fmul.s ft5, ft1, ft3
    fsub.s ft4, ft4, ft5
    fmul.s ft5, ft0, ft3
    fmul.s ft6, ft1, ft2
    fadd.s ft5, ft5, ft6
    slli   t0, s7, 2
    add    t1, s0, t0; add t2, s1, t0
    flw    ft6, 0(t1); flw ft7, 0(t2)
    fadd.s ft8, ft6, ft4; fsw ft8, 0(t1)
    fadd.s ft9, ft7, ft5; fsw ft9, 0(t2)
    add    t0, s7, s6
    slli   t0, t0, 2
    add    t1, s0, t0; add t2, s1, t0
    fsub.s ft8, ft6, ft4; fsw ft8, 0(t1)
    fsub.s ft9, ft7, ft5; fsw ft9, 0(t2)
    addi   s7, s7, 1
    j      .Lrh_lp
.Lrh_dn:
    ld   s8, 16(sp); ld   s7, 24(sp); ld   s6, 32(sp)
    ld   s5, 40(sp); ld   s4, 48(sp); ld   s3, 56(sp)
    ld   s2, 64(sp); ld   s1, 72(sp); ld   s0, 80(sp)
    ld   ra, 88(sp)
    addi sp, sp, 96
    ret

# -----------------------------------------------------------------
# butterfly_recursive
# in: a0=xr*, a1=xi*, a2=wr*, a3=wi*, a4=n
# Sets N_orig = n and calls helper
# -----------------------------------------------------------------
butterfly_recursive:
    addi sp, sp, -16
    sd   ra, 8(sp)
    mv   a5, a4
    call butterfly_recursive_helper
    ld   ra, 8(sp)
    addi sp, sp, 16
    ret

# -----------------------------------------------------------------
# fft_1d_recursive
# in: a0=xr*, a1=xi*, a2=wr*, a3=wi*, a4=n
# Wrapper: bit-reverse then recursive butterfly
# -----------------------------------------------------------------
fft_1d_recursive:
    addi sp, sp, -64
    sd   ra, 56(sp); sd   s0, 48(sp); sd   s1, 40(sp)
    sd   s2, 32(sp); sd   s3, 24(sp); sd   s4, 16(sp)

    mv   s0, a0; mv s1, a1; mv s2, a2; mv s3, a3; mv s4, a4

    mv   a0, s0; mv a1, s1; mv a2, s4
    call bit_reverse_array

    mv   a0, s0; mv a1, s1; mv a2, s2; mv a3, s3; mv a4, s4
    call butterfly_recursive

    ld   s4, 16(sp); ld   s3, 24(sp); ld   s2, 32(sp)
    ld   s1, 40(sp); ld   s0, 48(sp); ld   ra, 56(sp)
    addi sp, sp, 64
    ret

# -----------------------------------------------------------------
# print_array
# in: a0=xr*, a1=xi*, a2=n
# -----------------------------------------------------------------
print_array:
    addi sp, sp, -48
    sd   ra, 40(sp); sd   s0, 32(sp); sd   s1, 24(sp)
    sd   s2, 16(sp); sd   s3, 8(sp)

    mv   s0, a0; mv s1, a1; mv s2, a2
    li   s3, 0
.Lpa_lp:
    bge  s3, s2, .Lpa_dn
    slli t0, s3, 2
    add  t1, s0, t0; flw ft0, 0(t1)
    add  t1, s1, t0; flw ft1, 0(t1)
    fcvt.d.s ft0, ft0
    fcvt.d.s ft1, ft1
    fmv.x.d  a2, ft0
    fmv.x.d  a3, ft1
    la   a0, fmt_bin
    mv   a1, s3
    call printf
    addi s3, s3, 1
    j    .Lpa_lp
.Lpa_dn:
    ld   s3, 8(sp);  ld   s2, 16(sp); ld   s1, 24(sp)
    ld   s0, 32(sp); ld   ra, 40(sp)
    addi sp, sp, 48
    ret

# -----------------------------------------------------------------
# copy_input  (leaf)
# in: a0=dst_r*, a1=dst_i*, a2=src_r*, a3=src_i*, a4=n
# -----------------------------------------------------------------
copy_input:
    li   t0, 0
.Lci_lp:
    bge  t0, a4, .Lci_dn
    slli t1, t0, 2
    add  t2, a2, t1; flw ft0, 0(t2)
    add  t3, a0, t1; fsw ft0, 0(t3)
    add  t2, a3, t1; flw ft0, 0(t2)
    add  t3, a1, t1; fsw ft0, 0(t3)
    addi t0, t0, 1
    j    .Lci_lp
.Lci_dn:
    ret

# -----------------------------------------------------------------
# run_test_for_n
# in: a0=N, a1=src_r*, a2=src_i*
# Prints raw input, bit-reversed array, iterative and recursive
# FFT outputs with cycle counts and stack usage
# -----------------------------------------------------------------
run_test_for_n:
    addi sp, sp, -96
    sd   ra, 88(sp); sd   s0, 80(sp); sd   s1, 72(sp)
    sd   s2, 64(sp); sd   s3, 56(sp); sd   s4, 48(sp)
    sd   s5, 40(sp); sd   s6, 32(sp)

    mv   s0, a0; mv s1, a1; mv s2, a2

    la   a0, fmt_sep;      call printf
    la   a0, fmt_test_hdr; mv a1, s0; call printf
    la   a0, fmt_raw_hdr;  call printf
    mv   a0, s1; mv a1, s2; mv a2, s0; call print_array

    la   a0, xr_iter; la a1, xi_iter
    mv   a2, s1;      mv a3, s2; mv a4, s0
    call copy_input

    la   a0, xr_iter; la a1, xi_iter; mv a2, s0
    call bit_reverse_array

    la   a0, fmt_br_hdr; call printf
    la   a0, xr_iter; la a1, xi_iter; mv a2, s0; call print_array

    la   a0, tw_real; la a1, tw_imag; mv a2, s0
    call generate_twiddle_factors

    rdcycle s3
    la   a0, xr_iter; la a1, xi_iter
    la   a2, tw_real; la a3, tw_imag; mv a4, s0
    call butterfly_iterative
    rdcycle t0
    sub  s4, t0, s3

    la   a0, fmt_iter_hdr; call printf
    la   a0, xr_iter; la a1, xi_iter; mv a2, s0; call print_array
    la   a0, fmt_cyc_i; mv a1, s4; call printf
    la   a0, fmt_stk_i; call printf

    la   a0, xr_rec; la a1, xi_rec
    mv   a2, s1;     mv a3, s2; mv a4, s0
    call copy_input

    la   a0, tw_real; la a1, tw_imag; mv a2, s0
    call generate_twiddle_factors

    rdcycle s3
    la   a0, xr_rec; la a1, xi_rec
    la   a2, tw_real; la a3, tw_imag; mv a4, s0
    call fft_1d_recursive
    rdcycle t0
    sub  s5, t0, s3

    la   a0, fmt_rec_hdr; call printf
    la   a0, xr_rec; la a1, xi_rec; mv a2, s0; call print_array
    la   a0, fmt_cyc_r; mv a1, s5; call printf

    mv   a0, s0
    call log2_int
    addi t0, a0, 1
    li   t1, 96
    mul  t0, t0, t1
    addi t0, t0, 80
    la   a0, fmt_stk_r; mv a1, t0; call printf

    ld   s6, 32(sp); ld   s5, 40(sp); ld   s4, 48(sp)
    ld   s3, 56(sp); ld   s2, 64(sp); ld   s1, 72(sp)
    ld   s0, 80(sp); ld   ra, 88(sp)
    addi sp, sp, 96
    ret

# -----------------------------------------------------------------
# main
# -----------------------------------------------------------------
main:
    addi sp, sp, -32
    sd   ra, 24(sp); sd   s0, 16(sp)

    li   a0, 8;  la a1, input_r_8;  la a2, input_i_8;  call run_test_for_n
    li   a0, 16; la a1, input_r_16; la a2, input_i_16; call run_test_for_n
    li   a0, 32; la a1, input_r_32; la a2, input_i_32; call run_test_for_n

    la   a0, fmt_sep; call printf
    li   a0, 0
    ld   s0, 16(sp); ld ra, 24(sp)
    addi sp, sp, 32
    ret
