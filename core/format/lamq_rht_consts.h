#ifndef RAD_LAMQ_RHT_CONSTS_H
#define RAD_LAMQ_RHT_CONSTS_H
#include <stdint.h>
// Exact PyTorch _rht_signs(768, 0) & _rht_signs(4096, 0) bitmasks (bit i=1 => -1.0f, 0 => +1.0f)
static constexpr uint32_t kLamqSigns768[24] = {
    0x2153dec4u, 0x6498aba7u, 0xa69ffd16u, 0x55baa113u, 0x104d11dbu, 0x1bd94f89u, 0xf3eec20bu, 0x3cb9315bu,
    0x3d4a803eu, 0x747de1c8u, 0xc885b266u, 0xef0bf34du, 0x1966c4ceu, 0xdf545731u, 0xa3852487u, 0x55c8832du,
    0x2c13b108u, 0x820fbd9cu, 0xac83f51eu, 0x37fba1e8u, 0xe0666e85u, 0x3f01c74eu, 0xb58d85d9u, 0x6a45d52cu,
};
static constexpr uint32_t kLamqSigns4096[128] = {
    0x2153dec4u, 0x6498aba7u, 0xa69ffd16u, 0x55baa113u, 0x104d11dbu, 0x1bd94f89u, 0xf3eec20bu, 0x3cb9315bu,
    0x3d4a803eu, 0x747de1c8u, 0xc885b266u, 0xef0bf34du, 0x1966c4ceu, 0xdf545731u, 0xa3852487u, 0x55c8832du,
    0x2c13b108u, 0x820fbd9cu, 0xac83f51eu, 0x37fba1e8u, 0xe0666e85u, 0x3f01c74eu, 0xb58d85d9u, 0x6a45d52cu,
    0x112ae0b0u, 0x54eecd66u, 0x5ec283a0u, 0xda950e79u, 0x27fdbf6du, 0x7499c6f3u, 0xa2a31874u, 0x032a754fu,
    0x058d2796u, 0x8a9d78a3u, 0x3a4ab8dfu, 0xc2e7df48u, 0xf28a3fbbu, 0xec742478u, 0x209a9c10u, 0xd798115bu,
    0xbc8a0ef1u, 0xe5b39785u, 0x3486ba99u, 0x756b7e96u, 0x37c690b3u, 0xffddcfd4u, 0x7898185fu, 0x6db31aceu,
    0x423571a6u, 0x9fe8e34fu, 0xb1c0a3efu, 0xbb867af8u, 0x5ebc99fdu, 0xf08c61c1u, 0x3e01f662u, 0x69193294u,
    0x5245fbf8u, 0x9a022ef0u, 0x18540581u, 0x6237ca00u, 0x0bf044f7u, 0x49a56531u, 0xae7e32acu, 0x0491935au,
    0x4913bec6u, 0x8fcf6935u, 0x80b052b8u, 0x3a71ca1cu, 0xa3bbb2fcu, 0xc4718355u, 0xce4c0a8du, 0xf8e9c0bau,
    0x9fac3f72u, 0x59ef188au, 0x8a88f52au, 0x3292ed28u, 0x6e29b6e8u, 0x03b07ea9u, 0xf4a559afu, 0xd1c71198u,
    0xdc5ca89bu, 0x787b44f3u, 0x276a86cdu, 0xd1e50369u, 0x70b465ebu, 0xc4eb4e59u, 0xb549dfa4u, 0x1b26f61du,
    0xcb4a9843u, 0xa2af2615u, 0xc8822ba9u, 0x038ad5e7u, 0x23c7321bu, 0xb2d18032u, 0x0a3e3a40u, 0x18c41dc3u,
    0x1c31f45du, 0x01714bbfu, 0x06a3c7d6u, 0x54770d8du, 0xb0c6ff21u, 0x658547fcu, 0x3c98d89fu, 0x208fa013u,
    0x1bab0fdau, 0x087a5703u, 0xa2665427u, 0x690f828fu, 0x1388ceb4u, 0xe7357020u, 0x1eb75045u, 0xf63b52f7u,
    0xb0cfeb35u, 0x40351304u, 0x10fd2263u, 0x5f92838eu, 0x6c70571eu, 0xeebd545eu, 0xfeedcb33u, 0x56124b0fu,
    0x67ddd5f4u, 0x2be43c2bu, 0x59d05c5au, 0x34e40b44u, 0xc8c4d6abu, 0x293f982fu, 0xc804050bu, 0x77920170u,
};
// Exact Paley(11)+I 12x12 +/-1 matrix (row-major B[r][c])
static constexpr int8_t kLamqPaley12[12][12] = {
    {  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1 },
    { -1,  1,  1, -1,  1,  1,  1, -1, -1, -1,  1, -1 },
    { -1, -1,  1,  1, -1,  1,  1,  1, -1, -1, -1,  1 },
    { -1,  1, -1,  1,  1, -1,  1,  1,  1, -1, -1, -1 },
    { -1, -1,  1, -1,  1,  1, -1,  1,  1,  1, -1, -1 },
    { -1, -1, -1,  1, -1,  1,  1, -1,  1,  1,  1, -1 },
    { -1, -1, -1, -1,  1, -1,  1,  1, -1,  1,  1,  1 },
    { -1,  1, -1, -1, -1,  1, -1,  1,  1, -1,  1,  1 },
    { -1,  1,  1, -1, -1, -1,  1, -1,  1,  1, -1,  1 },
    { -1,  1,  1,  1, -1, -1, -1,  1, -1,  1,  1, -1 },
    { -1, -1,  1,  1,  1, -1, -1, -1,  1, -1,  1,  1 },
    { -1,  1, -1,  1,  1,  1, -1, -1, -1,  1, -1,  1 },
};
#endif
