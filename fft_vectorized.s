.section .data
.balign 4

input_r_8:
        .float  1.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, 1.0
input_i_8:
        .float  0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

input_r_16:
        .float  1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0
        .float  0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0
input_i_16:
        .float  0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        .float  0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

input_r_32:
        .float  1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0
        .float  8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0
        .float  1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0
        .float  8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0
input_i_32:
        .float  0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        .float  0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        .float  0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        .float  0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0


.section .rodata
.balign 4

const_2pi:      .float  6.28318530717959
const_1f:       .float  1.0

.balign 1
fmt_sep:        .string "\n================================================\n"
fmt_test_hdr:   .string "TESTING N = %d\n"
fmt_raw_hdr:    .string "\n [Raw Input]\n"
fmt_br_hdr:     .string "\n [After Vectorized Bit-Reversal]\n"
fmt_vec_hdr:    .string "\n [Vectorized Iterative FFT Output]\n"
fmt_cyc_v:      .string " Vectorized butterfly cycles : %lu\n"
fmt_stk_v:      .string " Vectorized max stack        : 96 bytes (butterfly)\n"
fmt_bin:        .string " [%2d]: %9.4f + %9.4fi\n"

.section .bss
.balign 4

xr_vec:         .space 128
xi_vec:         .space 128
tw_real:        .space  64
tw_imag:        .space  64
buf_r:          .space 128
buf_i:          .space 128


.section .text
.globl main

log2_int:
        li      a1, 0
.Ll2_lp:
        li      t0, 1
        ble     a0, t0, .Ll2_dn
        srli    a0, a0, 1
        addi    a1, a1, 1
        j       .Ll2_lp
.Ll2_dn:
        mv      a0, a1
        ret

vec_generate_twiddle_factors:
        addi    sp, sp, -112
        sd      ra,  104(sp)
        sd      s0,   96(sp); sd      s1,   88(sp); sd      s2,   80(sp)
        sd      s3,   72(sp); sd      s4,   64(sp); sd      s5,   56(sp)
        fsd     fs0,  48(sp); fsd     fs1,  40(sp); fsd     fs2,  32(sp)
        fsd     fs3,  24(sp); fsd     fs4,  16(sp)

        mv      s0, a0
        mv      s1, a1
        mv      s2, a2
        srli    s3, s2, 1

        la      t0, const_2pi
        flw     ft0, 0(t0)
        fneg.s  ft0, ft0
        fcvt.s.w ft1, s2
        fdiv.s  fs0, ft0, ft1

        fmv.s   fa0, fs0
        call    cosf
        fmv.s   fs1, fa0

        fmv.s   fa0, fs0
        call    sinf
        fmv.s   fs2, fa0

        vsetvli s4, s3, e32, m1, ta, ma

        fcvt.s.w ft0, s4
        fmul.s  fa0, fs0, ft0
        fmv.s   fs0, fa0

        call    cosf
        fmv.s   fs3, fa0

        fmv.s   fa0, fs0
        call    sinf
        fmv.s   fs4, fa0

        la      t0, const_1f
        flw     fa1, 0(t0)
        fcvt.s.w fa2, zero
        li      t1, 0

.Lgtv_first_chunk:
        bge     t1, s4, .Lgtv_first_done

        slli    t2, t1, 2
        add     t3, s0, t2;  fsw fa1, 0(t3)
        add     t3, s1, t2;  fsw fa2, 0(t3)


        fmul.s  ft0, fa1, fs1
        fmul.s  ft1, fa2, fs2
        fsub.s  ft2, ft0, ft1

        fmul.s  ft0, fa1, fs2
        fmul.s  ft1, fa2, fs1
        fadd.s  fa2, ft0, ft1
        fmv.s   fa1, ft2

        addi    t1, t1, 1
        j       .Lgtv_first_chunk

.Lgtv_first_done:
        
        vsetvli zero, s4, e32, m1, ta, ma
        vle32.v v1, (s0)
        vle32.v v2, (s1)

        mv      s5, s4

.Lgtv_chunk_loop:
        sub     t0, s3, s5
        blez    t0, .Lgtv_end

        vsetvli t1, t0, e32, m1, ta, ma

        vfmul.vf v3, v1, fs3
        vfmul.vf v4, v2, fs4
        vfsub.vv v5, v3, v4

        vfmul.vf v3, v1, fs4
        vfmul.vf v4, v2, fs3
        vfadd.vv v6, v3, v4

        slli    t2, s5, 2
        add     t3, s0, t2;  vse32.v v5, (t3)
        add     t3, s1, t2;  vse32.v v6, (t3)

        vmv.v.v v1, v5
        vmv.v.v v2, v6

        add     s5, s5, t1
        j       .Lgtv_chunk_loop

.Lgtv_end:
        ld      ra,  104(sp)
        ld      s0,   96(sp); ld      s1,   88(sp); ld      s2,   80(sp)
        ld      s3,   72(sp); ld      s4,   64(sp); ld      s5,   56(sp)
        fld     fs0,  48(sp); fld     fs1,  40(sp); fld     fs2,  32(sp)
        fld     fs3,  24(sp); fld     fs4,  16(sp)
        addi    sp, sp, 112
        ret


vec_bit_reverse_array:
        addi    sp, sp, -64
        sd      ra,  56(sp)
        sd      s0,  48(sp);  sd  s1, 40(sp);  sd  s2, 32(sp)
        sd      s3,  24(sp);  sd  s4, 16(sp)

        mv      s0, a0;  mv  s1, a1;  mv  s2, a2

        mv      a0, s2
        call    log2_int
        mv      s3, a0
        li      s4, 0

        
.Lvbr_lp:
        sub     t0, s2, s4
        blez    t0, .Lvbr_copy

        vsetvli t1, t0, e32, m1, ta, ma

        
        vid.v    v1
        vmv.v.x  v2, s4
        vadd.vv  v1, v1, v2

        vmv.v.i  v9, 0
        li t3, 0

.Lvbr_bits:
        bge     t3, s3, .Lvbr_bits_dn
        vsrl.vx  v10, v1, t3
        vand.vi  v10, v10, 1
        sub      t5, s3, t3
        addi     t5, t5, -1
        vsll.vx  v10, v10, t5
        vor.vv   v9, v9, v10
        addi     t3, t3, 1
        j        .Lvbr_bits

.Lvbr_bits_dn:
        
        vsll.vi  v10, v9, 2

        slli    t2, s4, 2
        
        la      t3, buf_r;  add t3, t3, t2
        vluxei32.v v11, (s0), v10
        vse32.v    v11, (t3)

        
        la      t3, buf_i;  add t3, t3, t2
        vluxei32.v v11, (s1), v10
        vse32.v    v11, (t3)

        add     s4, s4, t1
        j       .Lvbr_lp

        
.Lvbr_copy:
        li      s4, 0

.Lvbr_cp_lp:
        sub     t0, s2, s4
        blez    t0, .Lvbr_dn

        vsetvli t1, t0, e32, m1, ta, ma

        slli    t2, s4, 2
        la      t3, buf_r;  add t3, t3, t2
        vle32.v  v1, (t3)
        add      t4, s0, t2;  vse32.v v1, (t4)

        la      t3, buf_i;  add t3, t3, t2
        vle32.v  v1, (t3)
        add      t4, s1, t2;  vse32.v v1, (t4)

        add     s4, s4, t1
        j       .Lvbr_cp_lp

.Lvbr_dn:
        ld      s4, 16(sp);  ld  s3, 24(sp);  ld  s2, 32(sp)
        ld      s1, 40(sp);  ld  s0, 48(sp);  ld  ra, 56(sp)
        addi    sp, sp, 64
        ret

vec_butterfly_iterative:
        addi    sp, sp, -96
        sd      ra,  88(sp)
        sd      s0,  80(sp);  sd  s1, 72(sp);  sd  s2, 64(sp)
        sd      s3,  56(sp);  sd  s4, 48(sp);  sd  s5, 40(sp)
        sd      s6,  32(sp);  sd  s7, 24(sp);  sd  s8, 16(sp)
        sd      s9,   8(sp)

        mv      s0, a0
        mv      s1, a1
        mv      s2, a2
        mv      s3, a3
        mv      s4, a4

        li      s5, 2

.Lvi_outer:
        bgt     s5, s4, .Lvi_done

        srli    s6, s5, 1

        
        div     t0, s4, s5
        slli    s7, t0, 2

        li      s8, 0

.Lvi_jlp:
        bge     s8, s4, .Lvi_jnx

        li      s9, 0

.Lvi_klp:
        sub     t0, s6, s9
        blez    t0, .Lvi_knx

        vsetvli t1, t0, e32, m1, ta, ma

        mul     t2, s9, s7
        add     t3, s2, t2
        vlse32.v v1, (t3), s7
        add     t3, s3, t2
        vlse32.v v2, (t3), s7

        
        add     t2, s8, s9
        slli    t2, t2, 2
        add     t3, s0, t2;  vle32.v v3, (t3)
        add     t3, s1, t2;  vle32.v v4, (t3)

        
        add     t2, s8, s9
        add     t2, t2, s6
        slli    t2, t2, 2
        add     t3, s0, t2;  vle32.v v5, (t3)
        add     t3, s1, t2;  vle32.v v6, (t3)

        vfmul.vv v7, v1, v5
        vfmul.vv v8, v2, v6
        vfsub.vv v7, v7, v8

        vfmul.vv v8, v1, v6
        vfmul.vv v9, v2, v5
        vfadd.vv v8, v8, v9

        
        vfadd.vv v10, v3, v7
        vfadd.vv v11, v4, v8
        add     t2, s8, s9
        slli    t2, t2, 2
        add     t3, s0, t2;  vse32.v v10, (t3)
        add     t3, s1, t2;  vse32.v v11, (t3)

        vfsub.vv v10, v3, v7
        vfsub.vv v11, v4, v8
        add     t2, s8, s9
        add     t2, t2, s6
        slli    t2, t2, 2
        add     t3, s0, t2;  vse32.v v10, (t3)
        add     t3, s1, t2;  vse32.v v11, (t3)

        add     s9, s9, t1
        j       .Lvi_klp

.Lvi_knx:
        add     s8, s8, s5
        j       .Lvi_jlp

.Lvi_jnx:
        slli    s5, s5, 1
        j       .Lvi_outer

.Lvi_done:
        ld      s9,   8(sp);  ld  s8, 16(sp);  ld  s7, 24(sp)
        ld      s6,  32(sp);  ld  s5, 40(sp);  ld  s4, 48(sp)
        ld      s3,  56(sp);  ld  s2, 64(sp);  ld  s1, 72(sp)
        ld      s0,  80(sp);  ld  ra, 88(sp)
        addi    sp, sp, 96
        ret

fft_1d_vec:
        addi    sp, sp, -64
        sd      ra,  56(sp)
        sd      s0,  48(sp);  sd  s1, 40(sp);  sd  s2, 32(sp)
        sd      s3,  24(sp);  sd  s4, 16(sp)

        mv      s0, a0;  mv  s1, a1;  mv  s2, a2;  mv  s3, a3;  mv  s4, a4

        mv      a0, s0;  mv  a1, s1;  mv  a2, s4
        call    vec_bit_reverse_array

        mv      a0, s0;  mv  a1, s1;  mv  a2, s2;  mv  a3, s3;  mv  a4, s4
        call    vec_butterfly_iterative

        ld      s4, 16(sp);  ld  s3, 24(sp);  ld  s2, 32(sp)
        ld      s1, 40(sp);  ld  s0, 48(sp);  ld  ra, 56(sp)
        addi    sp, sp, 64
        ret

print_array:
        addi    sp, sp, -48
        sd      ra, 40(sp);  sd  s0, 32(sp);  sd  s1, 24(sp)
        sd      s2, 16(sp);  sd  s3,  8(sp)
        mv      s0, a0;  mv  s1, a1;  mv  s2, a2
        li      s3, 0
.Lpa_lp:
        bge     s3, s2, .Lpa_dn
        slli    t0, s3, 2
        add     t1, s0, t0;  flw ft0, 0(t1)
        add     t1, s1, t0;  flw ft1, 0(t1)
        fcvt.d.s ft0, ft0
        fcvt.d.s ft1, ft1
        fmv.x.d  a2, ft0
        fmv.x.d  a3, ft1
        la      a0, fmt_bin;  mv a1, s3
        call    printf
        addi    s3, s3, 1
        j       .Lpa_lp
.Lpa_dn:
        ld      s3,  8(sp);  ld  s2, 16(sp);  ld  s1, 24(sp)
        ld      s0, 32(sp);  ld  ra, 40(sp)
        addi    sp, sp, 48
        ret


copy_input:
        li      t0, 0
.Lci_lp:
        bge     t0, a4, .Lci_dn
        slli    t1, t0, 2
        add     t2, a2, t1;  flw ft0, 0(t2);  add t3, a0, t1;  fsw ft0, 0(t3)
        add     t2, a3, t1;  flw ft0, 0(t2);  add t3, a1, t1;  fsw ft0, 0(t3)
        addi    t0, t0, 1;   j .Lci_lp
.Lci_dn:
        ret


run_test_vec:
        addi    sp, sp, -64
        sd      ra,  56(sp)
        sd      s0,  48(sp);  sd  s1, 40(sp);  sd  s2, 32(sp)
        sd      s3,  24(sp);  sd  s4, 16(sp)

        mv      s0, a0
        mv      s1, a1
        mv      s2, a2

        la      a0, fmt_sep;  call printf
        la      a0, fmt_test_hdr;  mv a1, s0;  call printf

        la      a0, fmt_raw_hdr;  call printf
        mv      a0, s1;  mv a1, s2;  mv a2, s0;  call print_array

        la      a0, xr_vec;  la a1, xi_vec
        mv      a2, s1;  mv a3, s2;  mv a4, s0
        call    copy_input

        la      a0, xr_vec;  la a1, xi_vec;  mv a2, s0
        call    vec_bit_reverse_array

        la      a0, fmt_br_hdr;  call printf
        la      a0, xr_vec;  la a1, xi_vec;  mv a2, s0;  call print_array

        la      a0, tw_real;  la a1, tw_imag;  mv a2, s0
        call    vec_generate_twiddle_factors

        rdcycle s3
        la      a0, xr_vec;  la a1, xi_vec
        la      a2, tw_real;  la a3, tw_imag;  mv a4, s0
        call    vec_butterfly_iterative
        rdcycle t0
        sub     s4, t0, s3

        la      a0, fmt_vec_hdr;  call printf
        la      a0, xr_vec;  la a1, xi_vec;  mv a2, s0;  call print_array

        la      a0, fmt_cyc_v;  mv a1, s4;  call printf
        la      a0, fmt_stk_v;  call printf

        ld      s4, 16(sp);  ld  s3, 24(sp);  ld  s2, 32(sp)
        ld      s1, 40(sp);  ld  s0, 48(sp);  ld  ra, 56(sp)
        addi    sp, sp, 64
        ret


main:
        addi    sp, sp, -32
        sd      ra, 24(sp);  sd  s0, 16(sp)

        li  a0,  8;  la a1, input_r_8;  la a2, input_i_8;   call run_test_vec
        li  a0, 16;  la a1, input_r_16; la a2, input_i_16;  call run_test_vec
        li  a0, 32;  la a1, input_r_32; la a2, input_i_32;  call run_test_vec

        la  a0, fmt_sep;  call printf
        li  a0, 0
        ld  s0, 16(sp);  ld  ra, 24(sp)
        addi sp, sp, 32
        ret
