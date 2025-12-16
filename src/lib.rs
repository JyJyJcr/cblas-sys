//! Bindings to [CBLAS] \(C).
//!
//! ## [Architecture]
//!
//! [architecture]: https://blas-lapack-rs.github.io/architecture
//! [cblas]: https://en.wikipedia.org/wiki/BLAS

#![allow(non_camel_case_types)]
#![no_std]

/// An integer type used by BLAS.
#[cfg(not(cblas_int_64))]
pub type cblas_int = i32;
#[cfg(cblas_int_64)]
pub type cblas_int = i64;

/// A real number with 64-bit precision.
pub type cblas_double = f64;

/// A complex number with 64-bit parts.
pub type cblas_double_complex = [f64; 2];

/// A real number with 32-bit precision.
pub type cblas_float = f32;

/// A complex number with 32-bit parts.
pub type cblas_float_complex = [f32; 2];

/// A character type used by BLAS.
pub type cblas_char = core::ffi::c_char;

/// An index type used as return type by `cblas_i*amax`.
pub type CBLAS_INDEX = usize; // this should be c_size_t in future

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub enum CBLAS_LAYOUT {
    CblasRowMajor = 101,
    CblasColMajor = 102,
}
pub use self::CBLAS_LAYOUT::*;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub enum CBLAS_TRANSPOSE {
    CblasNoTrans = 111,
    CblasTrans = 112,
    CblasConjTrans = 113,
}
pub use self::CBLAS_TRANSPOSE::*;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub enum CBLAS_UPLO {
    CblasUpper = 121,
    CblasLower = 122,
}
pub use self::CBLAS_UPLO::*;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub enum CBLAS_DIAG {
    CblasNonUnit = 131,
    CblasUnit = 132,
}
pub use self::CBLAS_DIAG::*;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub enum CBLAS_SIDE {
    CblasLeft = 141,
    CblasRight = 142,
}
pub use self::CBLAS_SIDE::*;

pub type CBLAS_ORDER = CBLAS_LAYOUT;

include!(concat!(env!("OUT_DIR"), "/cblas_func.rs"));

// Level 1 (functions except for complex)
extern "C" {
    #[link_name = cblas_func!("dcabs1")]
    pub fn cblas_dcabs1(z: *const cblas_double_complex) -> cblas_double;
    #[link_name = cblas_func!("scabs1")]
    pub fn cblas_scabs1(c: *const cblas_float_complex) -> cblas_float;

    #[link_name = cblas_func!("sdsdot")]
    pub fn cblas_sdsdot(
        n: cblas_int,
        alpha: cblas_float,
        x: *const cblas_float,
        incx: cblas_int,
        y: *const cblas_float,
        incy: cblas_int,
    ) -> cblas_float;
    #[link_name = cblas_func!("dsdot")]
    pub fn cblas_dsdot(
        n: cblas_int,
        x: *const cblas_float,
        incx: cblas_int,
        y: *const cblas_float,
        incy: cblas_int,
    ) -> cblas_double;
    #[link_name = cblas_func!("sdot")]
    pub fn cblas_sdot(
        n: cblas_int,
        x: *const cblas_float,
        incx: cblas_int,
        y: *const cblas_float,
        incy: cblas_int,
    ) -> cblas_float;
    #[link_name = cblas_func!("ddot")]
    pub fn cblas_ddot(
        n: cblas_int,
        x: *const cblas_double,
        incx: cblas_int,
        y: *const cblas_double,
        incy: cblas_int,
    ) -> cblas_double;

    // Prefixes Z and C only
    #[link_name = cblas_func!("cdotu_sub")]
    pub fn cblas_cdotu_sub(
        n: cblas_int,
        x: *const cblas_float_complex,
        incx: cblas_int,
        y: *const cblas_float_complex,
        incy: cblas_int,
        dotu: *mut cblas_float_complex,
    );
    #[link_name = cblas_func!("cdotc_sub")]
    pub fn cblas_cdotc_sub(
        n: cblas_int,
        x: *const cblas_float_complex,
        incx: cblas_int,
        y: *const cblas_float_complex,
        incy: cblas_int,
        dotc: *mut cblas_float_complex,
    );

    #[link_name = cblas_func!("zdotu_sub")]
    pub fn cblas_zdotu_sub(
        n: cblas_int,
        x: *const cblas_double_complex,
        incx: cblas_int,
        y: *const cblas_double_complex,
        incy: cblas_int,
        dotu: *mut cblas_double_complex,
    );
    #[link_name = cblas_func!("zdotc_sub")]
    pub fn cblas_zdotc_sub(
        n: cblas_int,
        x: *const cblas_double_complex,
        incx: cblas_int,
        y: *const cblas_double_complex,
        incy: cblas_int,
        dotc: *mut cblas_double_complex,
    );

    // Prefixes S, D, SC, and DZ
    #[link_name = cblas_func!("snrm2")]
    pub fn cblas_snrm2(n: cblas_int, x: *const cblas_float, incx: cblas_int) -> cblas_float;
    #[link_name = cblas_func!("sasum")]
    pub fn cblas_sasum(n: cblas_int, x: *const cblas_float, incx: cblas_int) -> cblas_float;

    #[link_name = cblas_func!("dnrm2")]
    pub fn cblas_dnrm2(n: cblas_int, x: *const cblas_double, incx: cblas_int) -> cblas_double;
    #[link_name = cblas_func!("dasum")]
    pub fn cblas_dasum(n: cblas_int, x: *const cblas_double, incx: cblas_int) -> cblas_double;

    #[link_name = cblas_func!("scnrm2")]
    pub fn cblas_scnrm2(
        n: cblas_int,
        x: *const cblas_float_complex,
        incx: cblas_int,
    ) -> cblas_float;
    #[link_name = cblas_func!("scasum")]
    pub fn cblas_scasum(
        n: cblas_int,
        x: *const cblas_float_complex,
        incx: cblas_int,
    ) -> cblas_float;

    #[link_name = cblas_func!("dznrm2")]
    pub fn cblas_dznrm2(
        n: cblas_int,
        x: *const cblas_double_complex,
        incx: cblas_int,
    ) -> cblas_double;
    #[link_name = cblas_func!("dzasum")]
    pub fn cblas_dzasum(
        n: cblas_int,
        x: *const cblas_double_complex,
        incx: cblas_int,
    ) -> cblas_double;

    // Standard prefixes (S, D, C, and Z)
    #[link_name = cblas_func!("isamax")]
    pub fn cblas_isamax(n: cblas_int, x: *const cblas_float, incx: cblas_int) -> CBLAS_INDEX;
    #[link_name = cblas_func!("idamax")]
    pub fn cblas_idamax(n: cblas_int, x: *const cblas_double, incx: cblas_int) -> CBLAS_INDEX;
    #[link_name = cblas_func!("icamax")]
    pub fn cblas_icamax(
        n: cblas_int,
        x: *const cblas_float_complex,
        incx: cblas_int,
    ) -> CBLAS_INDEX;
    #[link_name = cblas_func!("izamax")]
    pub fn cblas_izamax(
        n: cblas_int,
        x: *const cblas_double_complex,
        incx: cblas_int,
    ) -> CBLAS_INDEX;
}

// Level 1 (routines)
extern "C" {
    // Standard prefixes (S, D, C, and Z)
    #[link_name = cblas_func!("sswap")]
    pub fn cblas_sswap(
        n: cblas_int,
        x: *mut cblas_float,
        incx: cblas_int,
        y: *mut cblas_float,
        incy: cblas_int,
    );
    #[link_name = cblas_func!("scopy")]
    pub fn cblas_scopy(
        n: cblas_int,
        x: *const cblas_float,
        incx: cblas_int,
        y: *mut cblas_float,
        incy: cblas_int,
    );
    #[link_name = cblas_func!("saxpy")]
    pub fn cblas_saxpy(
        n: cblas_int,
        alpha: cblas_float,
        x: *const cblas_float,
        incx: cblas_int,
        y: *mut cblas_float,
        incy: cblas_int,
    );
    #[link_name = cblas_func!("dswap")]
    pub fn cblas_dswap(
        n: cblas_int,
        x: *mut cblas_double,
        incx: cblas_int,
        y: *mut cblas_double,
        incy: cblas_int,
    );
    #[link_name = cblas_func!("dcopy")]
    pub fn cblas_dcopy(
        n: cblas_int,
        x: *const cblas_double,
        incx: cblas_int,
        y: *mut cblas_double,
        incy: cblas_int,
    );
    #[link_name = cblas_func!("daxpy")]
    pub fn cblas_daxpy(
        n: cblas_int,
        alpha: cblas_double,
        x: *const cblas_double,
        incx: cblas_int,
        y: *mut cblas_double,
        incy: cblas_int,
    );

    #[link_name = cblas_func!("cswap")]
    pub fn cblas_cswap(
        n: cblas_int,
        x: *mut cblas_float_complex,
        incx: cblas_int,
        y: *mut cblas_float_complex,
        incy: cblas_int,
    );
    #[link_name = cblas_func!("ccopy")]
    pub fn cblas_ccopy(
        n: cblas_int,
        x: *const cblas_float_complex,
        incx: cblas_int,
        y: *mut cblas_float_complex,
        incy: cblas_int,
    );
    #[link_name = cblas_func!("caxpy")]
    pub fn cblas_caxpy(
        n: cblas_int,
        alpha: *const cblas_float_complex,
        x: *const cblas_float_complex,
        incx: cblas_int,
        y: *mut cblas_float_complex,
        incy: cblas_int,
    );

    #[link_name = cblas_func!("zswap")]
    pub fn cblas_zswap(
        n: cblas_int,
        x: *mut cblas_double_complex,
        incx: cblas_int,
        y: *mut cblas_double_complex,
        incy: cblas_int,
    );
    #[link_name = cblas_func!("zcopy")]
    pub fn cblas_zcopy(
        n: cblas_int,
        x: *const cblas_double_complex,
        incx: cblas_int,
        y: *mut cblas_double_complex,
        incy: cblas_int,
    );
    #[link_name = cblas_func!("zaxpy")]
    pub fn cblas_zaxpy(
        n: cblas_int,
        alpha: *const cblas_double_complex,
        x: *const cblas_double_complex,
        incx: cblas_int,
        y: *mut cblas_double_complex,
        incy: cblas_int,
    );

    // Prefixes S and D only
    #[link_name = cblas_func!("srotg")]
    pub fn cblas_srotg(
        a: *mut cblas_float,
        b: *mut cblas_float,
        c: *mut cblas_float,
        s: *mut cblas_float,
    );
    #[link_name = cblas_func!("srotmg")]
    pub fn cblas_srotmg(
        d1: *mut cblas_float,
        d2: *mut cblas_float,
        b1: *mut cblas_float,
        b2: cblas_float,
        p: *mut cblas_float,
    );
    #[link_name = cblas_func!("srot")]
    pub fn cblas_srot(
        n: cblas_int,
        x: *mut cblas_float,
        incx: cblas_int,
        y: *mut cblas_float,
        incy: cblas_int,
        c: cblas_float,
        s: cblas_float,
    );
    #[link_name = cblas_func!("srotm")]
    pub fn cblas_srotm(
        n: cblas_int,
        x: *mut cblas_float,
        incx: cblas_int,
        y: *mut cblas_float,
        incy: cblas_int,
        p: *const cblas_float,
    );

    #[link_name = cblas_func!("drotg")]
    pub fn cblas_drotg(
        a: *mut cblas_double,
        b: *mut cblas_double,
        c: *mut cblas_double,
        s: *mut cblas_double,
    );
    #[link_name = cblas_func!("drotmg")]
    pub fn cblas_drotmg(
        d1: *mut cblas_double,
        d2: *mut cblas_double,
        b1: *mut cblas_double,
        b2: cblas_double,
        p: *mut cblas_double,
    );
    #[link_name = cblas_func!("drot")]
    pub fn cblas_drot(
        n: cblas_int,
        x: *mut cblas_double,
        incx: cblas_int,
        y: *mut cblas_double,
        incy: cblas_int,
        c: cblas_double,
        s: cblas_double,
    );
    #[link_name = cblas_func!("drotm")]
    pub fn cblas_drotm(
        n: cblas_int,
        x: *mut cblas_double,
        incx: cblas_int,
        y: *mut cblas_double,
        incy: cblas_int,
        p: *const cblas_double,
    );

    // Prefixes S, D, C, Z, CS, and ZD
    #[link_name = cblas_func!("sscal")]
    pub fn cblas_sscal(n: cblas_int, alpha: cblas_float, x: *mut cblas_float, incx: cblas_int);
    #[link_name = cblas_func!("dscal")]
    pub fn cblas_dscal(n: cblas_int, alpha: cblas_double, x: *mut cblas_double, incx: cblas_int);
    #[link_name = cblas_func!("cscal")]
    pub fn cblas_cscal(
        n: cblas_int,
        alpha: *const cblas_float_complex,
        x: *mut cblas_float_complex,
        incx: cblas_int,
    );
    #[link_name = cblas_func!("zscal")]
    pub fn cblas_zscal(
        n: cblas_int,
        alpha: *const cblas_double_complex,
        x: *mut cblas_double_complex,
        incx: cblas_int,
    );
    #[link_name = cblas_func!("csscal")]
    pub fn cblas_csscal(
        n: cblas_int,
        alpha: cblas_float,
        x: *mut cblas_float_complex,
        incx: cblas_int,
    );
    #[link_name = cblas_func!("zdscal")]
    pub fn cblas_zdscal(
        n: cblas_int,
        alpha: cblas_double,
        x: *mut cblas_double_complex,
        incx: cblas_int,
    );
}

// Level 2
extern "C" {
    // Standard prefixes (S, D, C, and Z)
    #[link_name = cblas_func!("sgemv")]
    pub fn cblas_sgemv(
        layout: CBLAS_LAYOUT,
        transa: CBLAS_TRANSPOSE,
        m: cblas_int,
        n: cblas_int,
        alpha: cblas_float,
        a: *const cblas_float,
        lda: cblas_int,
        x: *const cblas_float,
        incx: cblas_int,
        beta: cblas_float,
        y: *mut cblas_float,
        incy: cblas_int,
    );
    #[link_name = cblas_func!("sgbmv")]
    pub fn cblas_sgbmv(
        layout: CBLAS_LAYOUT,
        transa: CBLAS_TRANSPOSE,
        m: cblas_int,
        n: cblas_int,
        kl: cblas_int,
        ku: cblas_int,
        alpha: cblas_float,
        a: *const cblas_float,
        lda: cblas_int,
        x: *const cblas_float,
        incx: cblas_int,
        beta: cblas_float,
        y: *mut cblas_float,
        incy: cblas_int,
    );
    #[link_name = cblas_func!("strmv")]
    pub fn cblas_strmv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        transa: CBLAS_TRANSPOSE,
        diag: CBLAS_DIAG,
        n: cblas_int,
        a: *const cblas_float,
        lda: cblas_int,
        x: *mut cblas_float,
        incx: cblas_int,
    );
    #[link_name = cblas_func!("stbmv")]
    pub fn cblas_stbmv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        transa: CBLAS_TRANSPOSE,
        diag: CBLAS_DIAG,
        n: cblas_int,
        k: cblas_int,
        a: *const cblas_float,
        lda: cblas_int,
        x: *mut cblas_float,
        incx: cblas_int,
    );
    #[link_name = cblas_func!("stpmv")]
    pub fn cblas_stpmv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        transa: CBLAS_TRANSPOSE,
        diag: CBLAS_DIAG,
        n: cblas_int,
        ap: *const cblas_float,
        x: *mut cblas_float,
        incx: cblas_int,
    );
    #[link_name = cblas_func!("strsv")]
    pub fn cblas_strsv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        transa: CBLAS_TRANSPOSE,
        diag: CBLAS_DIAG,
        n: cblas_int,
        a: *const cblas_float,
        lda: cblas_int,
        x: *mut cblas_float,
        incx: cblas_int,
    );
    #[link_name = cblas_func!("stbsv")]
    pub fn cblas_stbsv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        transa: CBLAS_TRANSPOSE,
        diag: CBLAS_DIAG,
        n: cblas_int,
        k: cblas_int,
        a: *const cblas_float,
        lda: cblas_int,
        x: *mut cblas_float,
        incx: cblas_int,
    );
    #[link_name = cblas_func!("stpsv")]
    pub fn cblas_stpsv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        transa: CBLAS_TRANSPOSE,
        diag: CBLAS_DIAG,
        n: cblas_int,
        ap: *const cblas_float,
        x: *mut cblas_float,
        incx: cblas_int,
    );

    #[link_name = cblas_func!("dgemv")]
    pub fn cblas_dgemv(
        layout: CBLAS_LAYOUT,
        transa: CBLAS_TRANSPOSE,
        m: cblas_int,
        n: cblas_int,
        alpha: cblas_double,
        a: *const cblas_double,
        lda: cblas_int,
        x: *const cblas_double,
        incx: cblas_int,
        beta: cblas_double,
        y: *mut cblas_double,
        incy: cblas_int,
    );
    #[link_name = cblas_func!("dgbmv")]
    pub fn cblas_dgbmv(
        layout: CBLAS_LAYOUT,
        transa: CBLAS_TRANSPOSE,
        m: cblas_int,
        n: cblas_int,
        kl: cblas_int,
        ku: cblas_int,
        alpha: cblas_double,
        a: *const cblas_double,
        lda: cblas_int,
        x: *const cblas_double,
        incx: cblas_int,
        beta: cblas_double,
        y: *mut cblas_double,
        incy: cblas_int,
    );
    #[link_name = cblas_func!("dtrmv")]
    pub fn cblas_dtrmv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        transa: CBLAS_TRANSPOSE,
        diag: CBLAS_DIAG,
        n: cblas_int,
        a: *const cblas_double,
        lda: cblas_int,
        x: *mut cblas_double,
        incx: cblas_int,
    );
    #[link_name = cblas_func!("dtbmv")]
    pub fn cblas_dtbmv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        transa: CBLAS_TRANSPOSE,
        diag: CBLAS_DIAG,
        n: cblas_int,
        k: cblas_int,
        a: *const cblas_double,
        lda: cblas_int,
        x: *mut cblas_double,
        incx: cblas_int,
    );
    #[link_name = cblas_func!("dtpmv")]
    pub fn cblas_dtpmv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        transa: CBLAS_TRANSPOSE,
        diag: CBLAS_DIAG,
        n: cblas_int,
        ap: *const cblas_double,
        x: *mut cblas_double,
        incx: cblas_int,
    );
    #[link_name = cblas_func!("dtrsv")]
    pub fn cblas_dtrsv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        transa: CBLAS_TRANSPOSE,
        diag: CBLAS_DIAG,
        n: cblas_int,
        a: *const cblas_double,
        lda: cblas_int,
        x: *mut cblas_double,
        incx: cblas_int,
    );
    #[link_name = cblas_func!("dtbsv")]
    pub fn cblas_dtbsv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        transa: CBLAS_TRANSPOSE,
        diag: CBLAS_DIAG,
        n: cblas_int,
        k: cblas_int,
        a: *const cblas_double,
        lda: cblas_int,
        x: *mut cblas_double,
        incx: cblas_int,
    );
    #[link_name = cblas_func!("dtpsv")]
    pub fn cblas_dtpsv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        transa: CBLAS_TRANSPOSE,
        diag: CBLAS_DIAG,
        n: cblas_int,
        ap: *const cblas_double,
        x: *mut cblas_double,
        incx: cblas_int,
    );

    #[link_name = cblas_func!("cgemv")]
    pub fn cblas_cgemv(
        layout: CBLAS_LAYOUT,
        transa: CBLAS_TRANSPOSE,
        m: cblas_int,
        n: cblas_int,
        alpha: *const cblas_float_complex,
        a: *const cblas_float_complex,
        lda: cblas_int,
        x: *const cblas_float_complex,
        incx: cblas_int,
        beta: *const cblas_float_complex,
        y: *mut cblas_float_complex,
        incy: cblas_int,
    );
    #[link_name = cblas_func!("cgbmv")]
    pub fn cblas_cgbmv(
        layout: CBLAS_LAYOUT,
        transa: CBLAS_TRANSPOSE,
        m: cblas_int,
        n: cblas_int,
        kl: cblas_int,
        ku: cblas_int,
        alpha: *const cblas_float_complex,
        a: *const cblas_float_complex,
        lda: cblas_int,
        x: *const cblas_float_complex,
        incx: cblas_int,
        beta: *const cblas_float_complex,
        y: *mut cblas_float_complex,
        incy: cblas_int,
    );
    #[link_name = cblas_func!("ctrmv")]
    pub fn cblas_ctrmv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        transa: CBLAS_TRANSPOSE,
        diag: CBLAS_DIAG,
        n: cblas_int,
        a: *const cblas_float_complex,
        lda: cblas_int,
        x: *mut cblas_float_complex,
        incx: cblas_int,
    );
    #[link_name = cblas_func!("ctbmv")]
    pub fn cblas_ctbmv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        transa: CBLAS_TRANSPOSE,
        diag: CBLAS_DIAG,
        n: cblas_int,
        k: cblas_int,
        a: *const cblas_float_complex,
        lda: cblas_int,
        x: *mut cblas_float_complex,
        incx: cblas_int,
    );
    #[link_name = cblas_func!("ctpmv")]
    pub fn cblas_ctpmv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        transa: CBLAS_TRANSPOSE,
        diag: CBLAS_DIAG,
        n: cblas_int,
        ap: *const cblas_float_complex,
        x: *mut cblas_float_complex,
        incx: cblas_int,
    );
    #[link_name = cblas_func!("ctrsv")]
    pub fn cblas_ctrsv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        transa: CBLAS_TRANSPOSE,
        diag: CBLAS_DIAG,
        n: cblas_int,
        a: *const cblas_float_complex,
        lda: cblas_int,
        x: *mut cblas_float_complex,
        incx: cblas_int,
    );
    #[link_name = cblas_func!("ctbsv")]
    pub fn cblas_ctbsv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        transa: CBLAS_TRANSPOSE,
        diag: CBLAS_DIAG,
        n: cblas_int,
        k: cblas_int,
        a: *const cblas_float_complex,
        lda: cblas_int,
        x: *mut cblas_float_complex,
        incx: cblas_int,
    );
    #[link_name = cblas_func!("ctpsv")]
    pub fn cblas_ctpsv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        transa: CBLAS_TRANSPOSE,
        diag: CBLAS_DIAG,
        n: cblas_int,
        ap: *const cblas_float_complex,
        x: *mut cblas_float_complex,
        incx: cblas_int,
    );

    #[link_name = cblas_func!("zgemv")]
    pub fn cblas_zgemv(
        layout: CBLAS_LAYOUT,
        transa: CBLAS_TRANSPOSE,
        m: cblas_int,
        n: cblas_int,
        alpha: *const cblas_double_complex,
        a: *const cblas_double_complex,
        lda: cblas_int,
        x: *const cblas_double_complex,
        incx: cblas_int,
        beta: *const cblas_double_complex,
        y: *mut cblas_double_complex,
        incy: cblas_int,
    );
    #[link_name = cblas_func!("zgbmv")]
    pub fn cblas_zgbmv(
        layout: CBLAS_LAYOUT,
        transa: CBLAS_TRANSPOSE,
        m: cblas_int,
        n: cblas_int,
        kl: cblas_int,
        ku: cblas_int,
        alpha: *const cblas_double_complex,
        a: *const cblas_double_complex,
        lda: cblas_int,
        x: *const cblas_double_complex,
        incx: cblas_int,
        beta: *const cblas_double_complex,
        y: *mut cblas_double_complex,
        incy: cblas_int,
    );
    #[link_name = cblas_func!("ztrmv")]
    pub fn cblas_ztrmv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        transa: CBLAS_TRANSPOSE,
        diag: CBLAS_DIAG,
        n: cblas_int,
        a: *const cblas_double_complex,
        lda: cblas_int,
        x: *mut cblas_double_complex,
        incx: cblas_int,
    );
    #[link_name = cblas_func!("ztbmv")]
    pub fn cblas_ztbmv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        transa: CBLAS_TRANSPOSE,
        diag: CBLAS_DIAG,
        n: cblas_int,
        k: cblas_int,
        a: *const cblas_double_complex,
        lda: cblas_int,
        x: *mut cblas_double_complex,
        incx: cblas_int,
    );
    #[link_name = cblas_func!("ztpmv")]
    pub fn cblas_ztpmv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        transa: CBLAS_TRANSPOSE,
        diag: CBLAS_DIAG,
        n: cblas_int,
        ap: *const cblas_double_complex,
        x: *mut cblas_double_complex,
        incx: cblas_int,
    );
    #[link_name = cblas_func!("ztrsv")]
    pub fn cblas_ztrsv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        transa: CBLAS_TRANSPOSE,
        diag: CBLAS_DIAG,
        n: cblas_int,
        a: *const cblas_double_complex,
        lda: cblas_int,
        x: *mut cblas_double_complex,
        incx: cblas_int,
    );
    #[link_name = cblas_func!("ztbsv")]
    pub fn cblas_ztbsv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        transa: CBLAS_TRANSPOSE,
        diag: CBLAS_DIAG,
        n: cblas_int,
        k: cblas_int,
        a: *const cblas_double_complex,
        lda: cblas_int,
        x: *mut cblas_double_complex,
        incx: cblas_int,
    );
    #[link_name = cblas_func!("ztpsv")]
    pub fn cblas_ztpsv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        transa: CBLAS_TRANSPOSE,
        diag: CBLAS_DIAG,
        n: cblas_int,
        ap: *const cblas_double_complex,
        x: *mut cblas_double_complex,
        incx: cblas_int,
    );

    // Prefixes S and D only
    #[link_name = cblas_func!("ssymv")]
    pub fn cblas_ssymv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        n: cblas_int,
        alpha: cblas_float,
        a: *const cblas_float,
        lda: cblas_int,
        x: *const cblas_float,
        incx: cblas_int,
        beta: cblas_float,
        y: *mut cblas_float,
        incy: cblas_int,
    );
    #[link_name = cblas_func!("ssbmv")]
    pub fn cblas_ssbmv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        n: cblas_int,
        k: cblas_int,
        alpha: cblas_float,
        a: *const cblas_float,
        lda: cblas_int,
        x: *const cblas_float,
        incx: cblas_int,
        beta: cblas_float,
        y: *mut cblas_float,
        incy: cblas_int,
    );
    #[link_name = cblas_func!("sspmv")]
    pub fn cblas_sspmv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        n: cblas_int,
        alpha: cblas_float,
        ap: *const cblas_float,
        x: *const cblas_float,
        incx: cblas_int,
        beta: cblas_float,
        y: *mut cblas_float,
        incy: cblas_int,
    );
    #[link_name = cblas_func!("sger")]
    pub fn cblas_sger(
        layout: CBLAS_LAYOUT,
        m: cblas_int,
        n: cblas_int,
        alpha: cblas_float,
        x: *const cblas_float,
        incx: cblas_int,
        y: *const cblas_float,
        incy: cblas_int,
        a: *mut cblas_float,
        lda: cblas_int,
    );
    #[link_name = cblas_func!("ssyr")]
    pub fn cblas_ssyr(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        n: cblas_int,
        alpha: cblas_float,
        x: *const cblas_float,
        incx: cblas_int,
        a: *mut cblas_float,
        lda: cblas_int,
    );
    #[link_name = cblas_func!("sspr")]
    pub fn cblas_sspr(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        n: cblas_int,
        alpha: cblas_float,
        x: *const cblas_float,
        incx: cblas_int,
        ap: *mut cblas_float,
    );
    #[link_name = cblas_func!("ssyr2")]
    pub fn cblas_ssyr2(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        n: cblas_int,
        alpha: cblas_float,
        x: *const cblas_float,
        incx: cblas_int,
        y: *const cblas_float,
        incy: cblas_int,
        a: *mut cblas_float,
        lda: cblas_int,
    );
    #[link_name = cblas_func!("sspr2")]
    pub fn cblas_sspr2(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        n: cblas_int,
        alpha: cblas_float,
        x: *const cblas_float,
        incx: cblas_int,
        y: *const cblas_float,
        incy: cblas_int,
        a: *mut cblas_float,
    );

    #[link_name = cblas_func!("dsymv")]
    pub fn cblas_dsymv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        n: cblas_int,
        alpha: cblas_double,
        a: *const cblas_double,
        lda: cblas_int,
        x: *const cblas_double,
        incx: cblas_int,
        beta: cblas_double,
        y: *mut cblas_double,
        incy: cblas_int,
    );
    #[link_name = cblas_func!("dsbmv")]
    pub fn cblas_dsbmv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        n: cblas_int,
        k: cblas_int,
        alpha: cblas_double,
        a: *const cblas_double,
        lda: cblas_int,
        x: *const cblas_double,
        incx: cblas_int,
        beta: cblas_double,
        y: *mut cblas_double,
        incy: cblas_int,
    );
    #[link_name = cblas_func!("dspmv")]
    pub fn cblas_dspmv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        n: cblas_int,
        alpha: cblas_double,
        ap: *const cblas_double,
        x: *const cblas_double,
        incx: cblas_int,
        beta: cblas_double,
        y: *mut cblas_double,
        incy: cblas_int,
    );
    #[link_name = cblas_func!("dger")]
    pub fn cblas_dger(
        layout: CBLAS_LAYOUT,
        m: cblas_int,
        n: cblas_int,
        alpha: cblas_double,
        x: *const cblas_double,
        incx: cblas_int,
        y: *const cblas_double,
        incy: cblas_int,
        a: *mut cblas_double,
        lda: cblas_int,
    );
    #[link_name = cblas_func!("dsyr")]
    pub fn cblas_dsyr(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        n: cblas_int,
        alpha: cblas_double,
        x: *const cblas_double,
        incx: cblas_int,
        a: *mut cblas_double,
        lda: cblas_int,
    );
    #[link_name = cblas_func!("dspr")]
    pub fn cblas_dspr(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        n: cblas_int,
        alpha: cblas_double,
        x: *const cblas_double,
        incx: cblas_int,
        ap: *mut cblas_double,
    );
    #[link_name = cblas_func!("dsyr2")]
    pub fn cblas_dsyr2(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        n: cblas_int,
        alpha: cblas_double,
        x: *const cblas_double,
        incx: cblas_int,
        y: *const cblas_double,
        incy: cblas_int,
        a: *mut cblas_double,
        lda: cblas_int,
    );
    #[link_name = cblas_func!("dspr2")]
    pub fn cblas_dspr2(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        n: cblas_int,
        alpha: cblas_double,
        x: *const cblas_double,
        incx: cblas_int,
        y: *const cblas_double,
        incy: cblas_int,
        a: *mut cblas_double,
    );

    // Prefixes C and Z only
    #[link_name = cblas_func!("chemv")]
    pub fn cblas_chemv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        n: cblas_int,
        alpha: *const cblas_float_complex,
        a: *const cblas_float_complex,
        lda: cblas_int,
        x: *const cblas_float_complex,
        incx: cblas_int,
        beta: *const cblas_float_complex,
        y: *mut cblas_float_complex,
        incy: cblas_int,
    );
    #[link_name = cblas_func!("chbmv")]
    pub fn cblas_chbmv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        n: cblas_int,
        k: cblas_int,
        alpha: *const cblas_float_complex,
        a: *const cblas_float_complex,
        lda: cblas_int,
        x: *const cblas_float_complex,
        incx: cblas_int,
        beta: *const cblas_float_complex,
        y: *mut cblas_float_complex,
        incy: cblas_int,
    );
    #[link_name = cblas_func!("chpmv")]
    pub fn cblas_chpmv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        n: cblas_int,
        alpha: *const cblas_float_complex,
        ap: *const cblas_float_complex,
        x: *const cblas_float_complex,
        incx: cblas_int,
        beta: *const cblas_float_complex,
        y: *mut cblas_float_complex,
        incy: cblas_int,
    );
    #[link_name = cblas_func!("cgeru")]
    pub fn cblas_cgeru(
        layout: CBLAS_LAYOUT,
        m: cblas_int,
        n: cblas_int,
        alpha: *const cblas_float_complex,
        x: *const cblas_float_complex,
        incx: cblas_int,
        y: *const cblas_float_complex,
        incy: cblas_int,
        a: *mut cblas_float_complex,
        lda: cblas_int,
    );
    #[link_name = cblas_func!("cgerc")]
    pub fn cblas_cgerc(
        layout: CBLAS_LAYOUT,
        m: cblas_int,
        n: cblas_int,
        alpha: *const cblas_float_complex,
        x: *const cblas_float_complex,
        incx: cblas_int,
        y: *const cblas_float_complex,
        incy: cblas_int,
        a: *mut cblas_float_complex,
        lda: cblas_int,
    );
    #[link_name = cblas_func!("cher")]
    pub fn cblas_cher(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        n: cblas_int,
        alpha: cblas_float,
        x: *const cblas_float_complex,
        incx: cblas_int,
        a: *mut cblas_float_complex,
        lda: cblas_int,
    );
    #[link_name = cblas_func!("chpr")]
    pub fn cblas_chpr(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        n: cblas_int,
        alpha: cblas_float,
        x: *const cblas_float_complex,
        incx: cblas_int,
        a: *mut cblas_float_complex,
    );
    #[link_name = cblas_func!("cher2")]
    pub fn cblas_cher2(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        n: cblas_int,
        alpha: *const cblas_float_complex,
        x: *const cblas_float_complex,
        incx: cblas_int,
        y: *const cblas_float_complex,
        incy: cblas_int,
        a: *mut cblas_float_complex,
        lda: cblas_int,
    );
    #[link_name = cblas_func!("chpr2")]
    pub fn cblas_chpr2(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        n: cblas_int,
        alpha: *const cblas_float_complex,
        x: *const cblas_float_complex,
        incx: cblas_int,
        y: *const cblas_float_complex,
        incy: cblas_int,
        ap: *mut cblas_float_complex,
    );

    #[link_name = cblas_func!("zhemv")]
    pub fn cblas_zhemv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        n: cblas_int,
        alpha: *const cblas_double_complex,
        a: *const cblas_double_complex,
        lda: cblas_int,
        x: *const cblas_double_complex,
        incx: cblas_int,
        beta: *const cblas_double_complex,
        y: *mut cblas_double_complex,
        incy: cblas_int,
    );
    #[link_name = cblas_func!("zhbmv")]
    pub fn cblas_zhbmv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        n: cblas_int,
        k: cblas_int,
        alpha: *const cblas_double_complex,
        a: *const cblas_double_complex,
        lda: cblas_int,
        x: *const cblas_double_complex,
        incx: cblas_int,
        beta: *const cblas_double_complex,
        y: *mut cblas_double_complex,
        incy: cblas_int,
    );
    #[link_name = cblas_func!("zhpmv")]
    pub fn cblas_zhpmv(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        n: cblas_int,
        alpha: *const cblas_double_complex,
        ap: *const cblas_double_complex,
        x: *const cblas_double_complex,
        incx: cblas_int,
        beta: *const cblas_double_complex,
        y: *mut cblas_double_complex,
        incy: cblas_int,
    );
    #[link_name = cblas_func!("zgeru")]
    pub fn cblas_zgeru(
        layout: CBLAS_LAYOUT,
        m: cblas_int,
        n: cblas_int,
        alpha: *const cblas_double_complex,
        x: *const cblas_double_complex,
        incx: cblas_int,
        y: *const cblas_double_complex,
        incy: cblas_int,
        a: *mut cblas_double_complex,
        lda: cblas_int,
    );
    #[link_name = cblas_func!("zgerc")]
    pub fn cblas_zgerc(
        layout: CBLAS_LAYOUT,
        m: cblas_int,
        n: cblas_int,
        alpha: *const cblas_double_complex,
        x: *const cblas_double_complex,
        incx: cblas_int,
        y: *const cblas_double_complex,
        incy: cblas_int,
        a: *mut cblas_double_complex,
        lda: cblas_int,
    );
    #[link_name = cblas_func!("zher")]
    pub fn cblas_zher(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        n: cblas_int,
        alpha: cblas_double,
        x: *const cblas_double_complex,
        incx: cblas_int,
        a: *mut cblas_double_complex,
        lda: cblas_int,
    );
    #[link_name = cblas_func!("zhpr")]
    pub fn cblas_zhpr(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        n: cblas_int,
        alpha: cblas_double,
        x: *const cblas_double_complex,
        incx: cblas_int,
        a: *mut cblas_double_complex,
    );
    #[link_name = cblas_func!("zher2")]
    pub fn cblas_zher2(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        n: cblas_int,
        alpha: *const cblas_double_complex,
        x: *const cblas_double_complex,
        incx: cblas_int,
        y: *const cblas_double_complex,
        incy: cblas_int,
        a: *mut cblas_double_complex,
        lda: cblas_int,
    );
    #[link_name = cblas_func!("zhpr2")]
    pub fn cblas_zhpr2(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        n: cblas_int,
        alpha: *const cblas_double_complex,
        x: *const cblas_double_complex,
        incx: cblas_int,
        y: *const cblas_double_complex,
        incy: cblas_int,
        ap: *mut cblas_double_complex,
    );
}

// Level 3
extern "C" {
    // Standard prefixes (S, D, C, and Z)
    #[link_name = cblas_func!("sgemm")]
    pub fn cblas_sgemm(
        layout: CBLAS_LAYOUT,
        transa: CBLAS_TRANSPOSE,
        transb: CBLAS_TRANSPOSE,
        m: cblas_int,
        n: cblas_int,
        k: cblas_int,
        alpha: cblas_float,
        a: *const cblas_float,
        lda: cblas_int,
        b: *const cblas_float,
        ldb: cblas_int,
        beta: cblas_float,
        c: *mut cblas_float,
        ldc: cblas_int,
    );
    #[link_name = cblas_func!("ssymm")]
    pub fn cblas_ssymm(
        layout: CBLAS_LAYOUT,
        side: CBLAS_SIDE,
        uplo: CBLAS_UPLO,
        m: cblas_int,
        n: cblas_int,
        alpha: cblas_float,
        a: *const cblas_float,
        lda: cblas_int,
        b: *const cblas_float,
        ldb: cblas_int,
        beta: cblas_float,
        c: *mut cblas_float,
        ldc: cblas_int,
    );
    #[link_name = cblas_func!("ssyrk")]
    pub fn cblas_ssyrk(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        trans: CBLAS_TRANSPOSE,
        n: cblas_int,
        k: cblas_int,
        alpha: cblas_float,
        a: *const cblas_float,
        lda: cblas_int,
        beta: cblas_float,
        c: *mut cblas_float,
        ldc: cblas_int,
    );
    #[link_name = cblas_func!("ssyr2k")]
    pub fn cblas_ssyr2k(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        trans: CBLAS_TRANSPOSE,
        n: cblas_int,
        k: cblas_int,
        alpha: cblas_float,
        a: *const cblas_float,
        lda: cblas_int,
        b: *const cblas_float,
        ldb: cblas_int,
        beta: cblas_float,
        c: *mut cblas_float,
        ldc: cblas_int,
    );
    #[link_name = cblas_func!("strmm")]
    pub fn cblas_strmm(
        layout: CBLAS_LAYOUT,
        side: CBLAS_SIDE,
        uplo: CBLAS_UPLO,
        transa: CBLAS_TRANSPOSE,
        diag: CBLAS_DIAG,
        m: cblas_int,
        n: cblas_int,
        alpha: cblas_float,
        a: *const cblas_float,
        lda: cblas_int,
        b: *mut cblas_float,
        ldb: cblas_int,
    );
    #[link_name = cblas_func!("strsm")]
    pub fn cblas_strsm(
        layout: CBLAS_LAYOUT,
        side: CBLAS_SIDE,
        uplo: CBLAS_UPLO,
        transa: CBLAS_TRANSPOSE,
        diag: CBLAS_DIAG,
        m: cblas_int,
        n: cblas_int,
        alpha: cblas_float,
        a: *const cblas_float,
        lda: cblas_int,
        b: *mut cblas_float,
        ldb: cblas_int,
    );

    #[link_name = cblas_func!("dgemm")]
    pub fn cblas_dgemm(
        layout: CBLAS_LAYOUT,
        transa: CBLAS_TRANSPOSE,
        transb: CBLAS_TRANSPOSE,
        m: cblas_int,
        n: cblas_int,
        k: cblas_int,
        alpha: cblas_double,
        a: *const cblas_double,
        lda: cblas_int,
        b: *const cblas_double,
        ldb: cblas_int,
        beta: cblas_double,
        c: *mut cblas_double,
        ldc: cblas_int,
    );
    #[link_name = cblas_func!("dsymm")]
    pub fn cblas_dsymm(
        layout: CBLAS_LAYOUT,
        side: CBLAS_SIDE,
        uplo: CBLAS_UPLO,
        m: cblas_int,
        n: cblas_int,
        alpha: cblas_double,
        a: *const cblas_double,
        lda: cblas_int,
        b: *const cblas_double,
        ldb: cblas_int,
        beta: cblas_double,
        c: *mut cblas_double,
        ldc: cblas_int,
    );
    #[link_name = cblas_func!("dsyrk")]
    pub fn cblas_dsyrk(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        trans: CBLAS_TRANSPOSE,
        n: cblas_int,
        k: cblas_int,
        alpha: cblas_double,
        a: *const cblas_double,
        lda: cblas_int,
        beta: cblas_double,
        c: *mut cblas_double,
        ldc: cblas_int,
    );
    #[link_name = cblas_func!("dsyr2k")]
    pub fn cblas_dsyr2k(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        trans: CBLAS_TRANSPOSE,
        n: cblas_int,
        k: cblas_int,
        alpha: cblas_double,
        a: *const cblas_double,
        lda: cblas_int,
        b: *const cblas_double,
        ldb: cblas_int,
        beta: cblas_double,
        c: *mut cblas_double,
        ldc: cblas_int,
    );
    #[link_name = cblas_func!("dtrmm")]
    pub fn cblas_dtrmm(
        layout: CBLAS_LAYOUT,
        side: CBLAS_SIDE,
        uplo: CBLAS_UPLO,
        transa: CBLAS_TRANSPOSE,
        diag: CBLAS_DIAG,
        m: cblas_int,
        n: cblas_int,
        alpha: cblas_double,
        a: *const cblas_double,
        lda: cblas_int,
        b: *mut cblas_double,
        ldb: cblas_int,
    );
    #[link_name = cblas_func!("dtrsm")]
    pub fn cblas_dtrsm(
        layout: CBLAS_LAYOUT,
        side: CBLAS_SIDE,
        uplo: CBLAS_UPLO,
        transa: CBLAS_TRANSPOSE,
        diag: CBLAS_DIAG,
        m: cblas_int,
        n: cblas_int,
        alpha: cblas_double,
        a: *const cblas_double,
        lda: cblas_int,
        b: *mut cblas_double,
        ldb: cblas_int,
    );

    #[link_name = cblas_func!("cgemm")]
    pub fn cblas_cgemm(
        layout: CBLAS_LAYOUT,
        transa: CBLAS_TRANSPOSE,
        transb: CBLAS_TRANSPOSE,
        m: cblas_int,
        n: cblas_int,
        k: cblas_int,
        alpha: *const cblas_float_complex,
        a: *const cblas_float_complex,
        lda: cblas_int,
        b: *const cblas_float_complex,
        ldb: cblas_int,
        beta: *const cblas_float_complex,
        c: *mut cblas_float_complex,
        ldc: cblas_int,
    );
    #[link_name = cblas_func!("csymm")]
    pub fn cblas_csymm(
        layout: CBLAS_LAYOUT,
        side: CBLAS_SIDE,
        uplo: CBLAS_UPLO,
        m: cblas_int,
        n: cblas_int,
        alpha: *const cblas_float_complex,
        a: *const cblas_float_complex,
        lda: cblas_int,
        b: *const cblas_float_complex,
        ldb: cblas_int,
        beta: *const cblas_float_complex,
        c: *mut cblas_float_complex,
        ldc: cblas_int,
    );
    #[link_name = cblas_func!("csyrk")]
    pub fn cblas_csyrk(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        trans: CBLAS_TRANSPOSE,
        n: cblas_int,
        k: cblas_int,
        alpha: *const cblas_float_complex,
        a: *const cblas_float_complex,
        lda: cblas_int,
        beta: *const cblas_float_complex,
        c: *mut cblas_float_complex,
        ldc: cblas_int,
    );
    #[link_name = cblas_func!("csyr2k")]
    pub fn cblas_csyr2k(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        trans: CBLAS_TRANSPOSE,
        n: cblas_int,
        k: cblas_int,
        alpha: *const cblas_float_complex,
        a: *const cblas_float_complex,
        lda: cblas_int,
        b: *const cblas_float_complex,
        ldb: cblas_int,
        beta: *const cblas_float_complex,
        c: *mut cblas_float_complex,
        ldc: cblas_int,
    );
    #[link_name = cblas_func!("ctrmm")]
    pub fn cblas_ctrmm(
        layout: CBLAS_LAYOUT,
        side: CBLAS_SIDE,
        uplo: CBLAS_UPLO,
        transa: CBLAS_TRANSPOSE,
        diag: CBLAS_DIAG,
        m: cblas_int,
        n: cblas_int,
        alpha: *const cblas_float_complex,
        a: *const cblas_float_complex,
        lda: cblas_int,
        b: *mut cblas_float_complex,
        ldb: cblas_int,
    );
    #[link_name = cblas_func!("ctrsm")]
    pub fn cblas_ctrsm(
        layout: CBLAS_LAYOUT,
        side: CBLAS_SIDE,
        uplo: CBLAS_UPLO,
        transa: CBLAS_TRANSPOSE,
        diag: CBLAS_DIAG,
        m: cblas_int,
        n: cblas_int,
        alpha: *const cblas_float_complex,
        a: *const cblas_float_complex,
        lda: cblas_int,
        b: *mut cblas_float_complex,
        ldb: cblas_int,
    );

    #[link_name = cblas_func!("zgemm")]
    pub fn cblas_zgemm(
        layout: CBLAS_LAYOUT,
        transa: CBLAS_TRANSPOSE,
        transb: CBLAS_TRANSPOSE,
        m: cblas_int,
        n: cblas_int,
        k: cblas_int,
        alpha: *const cblas_double_complex,
        a: *const cblas_double_complex,
        lda: cblas_int,
        b: *const cblas_double_complex,
        ldb: cblas_int,
        beta: *const cblas_double_complex,
        c: *mut cblas_double_complex,
        ldc: cblas_int,
    );
    #[link_name = cblas_func!("zsymm")]
    pub fn cblas_zsymm(
        layout: CBLAS_LAYOUT,
        side: CBLAS_SIDE,
        uplo: CBLAS_UPLO,
        m: cblas_int,
        n: cblas_int,
        alpha: *const cblas_double_complex,
        a: *const cblas_double_complex,
        lda: cblas_int,
        b: *const cblas_double_complex,
        ldb: cblas_int,
        beta: *const cblas_double_complex,
        c: *mut cblas_double_complex,
        ldc: cblas_int,
    );
    #[link_name = cblas_func!("zsyrk")]
    pub fn cblas_zsyrk(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        trans: CBLAS_TRANSPOSE,
        n: cblas_int,
        k: cblas_int,
        alpha: *const cblas_double_complex,
        a: *const cblas_double_complex,
        lda: cblas_int,
        beta: *const cblas_double_complex,
        c: *mut cblas_double_complex,
        ldc: cblas_int,
    );
    #[link_name = cblas_func!("zsyr2k")]
    pub fn cblas_zsyr2k(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        trans: CBLAS_TRANSPOSE,
        n: cblas_int,
        k: cblas_int,
        alpha: *const cblas_double_complex,
        a: *const cblas_double_complex,
        lda: cblas_int,
        b: *const cblas_double_complex,
        ldb: cblas_int,
        beta: *const cblas_double_complex,
        c: *mut cblas_double_complex,
        ldc: cblas_int,
    );
    #[link_name = cblas_func!("ztrmm")]
    pub fn cblas_ztrmm(
        layout: CBLAS_LAYOUT,
        side: CBLAS_SIDE,
        uplo: CBLAS_UPLO,
        transa: CBLAS_TRANSPOSE,
        diag: CBLAS_DIAG,
        m: cblas_int,
        n: cblas_int,
        alpha: *const cblas_double_complex,
        a: *const cblas_double_complex,
        lda: cblas_int,
        b: *mut cblas_double_complex,
        ldb: cblas_int,
    );
    #[link_name = cblas_func!("ztrsm")]
    pub fn cblas_ztrsm(
        layout: CBLAS_LAYOUT,
        side: CBLAS_SIDE,
        uplo: CBLAS_UPLO,
        transa: CBLAS_TRANSPOSE,
        diag: CBLAS_DIAG,
        m: cblas_int,
        n: cblas_int,
        alpha: *const cblas_double_complex,
        a: *const cblas_double_complex,
        lda: cblas_int,
        b: *mut cblas_double_complex,
        ldb: cblas_int,
    );

    // Prefixes C and Z only
    #[link_name = cblas_func!("chemm")]
    pub fn cblas_chemm(
        layout: CBLAS_LAYOUT,
        side: CBLAS_SIDE,
        uplo: CBLAS_UPLO,
        m: cblas_int,
        n: cblas_int,
        alpha: *const cblas_float_complex,
        a: *const cblas_float_complex,
        lda: cblas_int,
        b: *const cblas_float_complex,
        ldb: cblas_int,
        beta: *const cblas_float_complex,
        c: *mut cblas_float_complex,
        ldc: cblas_int,
    );
    #[link_name = cblas_func!("cherk")]
    pub fn cblas_cherk(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        trans: CBLAS_TRANSPOSE,
        n: cblas_int,
        k: cblas_int,
        alpha: cblas_float,
        a: *const cblas_float_complex,
        lda: cblas_int,
        beta: cblas_float,
        c: *mut cblas_float_complex,
        ldc: cblas_int,
    );
    #[link_name = cblas_func!("cher2k")]
    pub fn cblas_cher2k(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        trans: CBLAS_TRANSPOSE,
        n: cblas_int,
        k: cblas_int,
        alpha: *const cblas_float_complex,
        a: *const cblas_float_complex,
        lda: cblas_int,
        b: *const cblas_float_complex,
        ldb: cblas_int,
        beta: cblas_float,
        c: *mut cblas_float_complex,
        ldc: cblas_int,
    );

    #[link_name = cblas_func!("zhemm")]
    pub fn cblas_zhemm(
        layout: CBLAS_LAYOUT,
        side: CBLAS_SIDE,
        uplo: CBLAS_UPLO,
        m: cblas_int,
        n: cblas_int,
        alpha: *const cblas_double_complex,
        a: *const cblas_double_complex,
        lda: cblas_int,
        b: *const cblas_double_complex,
        ldb: cblas_int,
        beta: *const cblas_double_complex,
        c: *mut cblas_double_complex,
        ldc: cblas_int,
    );
    #[link_name = cblas_func!("zherk")]
    pub fn cblas_zherk(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        trans: CBLAS_TRANSPOSE,
        n: cblas_int,
        k: cblas_int,
        alpha: cblas_double,
        a: *const cblas_double_complex,
        lda: cblas_int,
        beta: cblas_double,
        c: *mut cblas_double_complex,
        ldc: cblas_int,
    );
    #[link_name = cblas_func!("zher2k")]
    pub fn cblas_zher2k(
        layout: CBLAS_LAYOUT,
        uplo: CBLAS_UPLO,
        trans: CBLAS_TRANSPOSE,
        n: cblas_int,
        k: cblas_int,
        alpha: *const cblas_double_complex,
        a: *const cblas_double_complex,
        lda: cblas_int,
        b: *const cblas_double_complex,
        ldb: cblas_int,
        beta: cblas_double,
        c: *mut cblas_double_complex,
        ldc: cblas_int,
    );
}

extern "C" {
    #[link_name = cblas_func!("xerbla")]
    pub fn cblas_xerbla(p: cblas_int, rout: *const cblas_char, form: *const cblas_char, ...);
}
