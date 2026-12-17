#include "qvac_grid/multimodal/image_media.h"
#include <png.h>
#include <jpeglib.h>
#include <algorithm>
#include <cctype>
#include <csetjmp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <cerrno>
#include <fcntl.h>
#include <limits>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>

namespace qvac_grid {
namespace {
std::string lower(std::string text) {
  std::transform(text.begin(),text.end(),text.begin(),[](unsigned char c){return std::tolower(c);}); return text;
}
std::string base64(std::string_view text) {
  constexpr std::string_view alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  if(text.size()%4) throw std::invalid_argument("invalid base64 image data");
  std::string result;
  for(std::size_t i=0;i<text.size();i+=4) {
    std::uint32_t value=0; int padding=0;
    for(int j=0;j<4;++j) {
      char c=text[i+j];
      if(c=='=') { if(j<2 || i+4!=text.size()) throw std::invalid_argument("invalid base64 padding"); ++padding; value<<=6; }
      else {
        auto n=alphabet.find(c);
        if(n==std::string_view::npos || padding) throw std::invalid_argument("invalid base64 image data");
        value=(value<<6)|n;
      }
    }
    result.push_back(value>>16); if(padding<2) result.push_back(value>>8); if(!padding) result.push_back(value);
  }
  return result;
}
at::Tensor chw(const unsigned char* pixels,std::int64_t h,std::int64_t w) {
  return at::from_blob(const_cast<unsigned char*>(pixels),{h,w,3},at::kByte).permute({2,0,1}).contiguous();
}
void check_pixels(std::uint64_t w,std::uint64_t h) {
  // Pillow Image.MAX_IMAGE_PIXELS; above twice the warning bound is an error.
  if(w==0 || h==0 || h>178956970ULL/w) throw std::invalid_argument("image exceeds Pillow decompression pixel limit");
}
struct PngRead { std::string_view bytes; std::size_t offset=0; };
void png_read(png_structp png,png_bytep out,png_size_t size) {
  auto& r=*static_cast<PngRead*>(png_get_io_ptr(png));
  if(size>r.bytes.size()-r.offset) png_error(png,"truncated PNG");
  std::memcpy(out,r.bytes.data()+r.offset,size); r.offset+=size;
}
struct JpegError { jpeg_error_mgr manager; std::jmp_buf jump; char message[JMSG_LENGTH_MAX]; };
struct DecodeStorage {
  unsigned char* raw=nullptr;
  png_bytep* rows=nullptr;
  ~DecodeStorage() { std::free(rows);std::free(raw); }
};
void jpeg_error(j_common_ptr ptr) {
  auto* e=reinterpret_cast<JpegError*>(ptr->err); ptr->err->format_message(ptr,e->message); std::longjmp(e->jump,1);
}
std::string read_local_media(const std::string& path,const MediaPolicy& policy,
    const std::function<bool()>& cancelled) {
  const auto short_path=path.size()<=100?path:path.substr(0,100)+"...";
  const int fd=open(path.c_str(),O_RDONLY|O_NONBLOCK);
  if(fd<0) {
    const int error=errno;
    if(error==ENOENT || error==ENOTDIR || error==EISDIR || error==ENAMETOOLONG || error==ELOOP || error==ENXIO)
      throw std::invalid_argument("Could not read media from path "+short_path+": "+std::strerror(error));
    throw std::system_error(error,std::generic_category(),"reading media");
  }
  struct Close {int fd;~Close(){close(fd);}} close_file{fd};
  struct stat info{};
  if(fstat(fd,&info)!=0) throw std::system_error(errno,std::generic_category(),"reading media");
  if(!S_ISREG(info.st_mode)) throw std::invalid_argument("Media path is not a regular file: "+short_path);
  if(policy.media_url_max_file_size_mb>std::numeric_limits<std::size_t>::max()/(1024*1024))
    throw std::invalid_argument("media file size limit overflows native size");
  const auto cap=policy.media_url_max_file_size_mb*1024*1024;
  const auto over_limit=[&] {
    throw std::invalid_argument("Media file exceeds the "+std::to_string(cap)+" byte limit: "+short_path);
  };
  if(cap && info.st_size>0 && static_cast<std::uintmax_t>(info.st_size)>cap) over_limit();
  std::string result;
  std::array<char,8192> chunk;
  for(;;) {
    if(cancelled && cancelled()) throw std::invalid_argument("image request cancelled");
    const auto count=read(fd,chunk.data(),cap?std::min(chunk.size(),cap-result.size()+1):chunk.size());
    if(count<0) {if(errno==EINTR) continue;throw std::system_error(errno,std::generic_category(),"reading media");}
    if(!count) break;
    result.append(chunk.data(),count);
    if(cap && result.size()>cap) over_limit();
  }
  return result;
}
} // namespace

std::string load_image_bytes(std::string_view source,const MediaPolicy& policy,const std::function<bool()>& cancelled) {
  if(cancelled && cancelled()) throw std::invalid_argument("image request cancelled");
  validate_image_source(source);
  std::string path(source);
  if(source.starts_with("file://")) {
    // Match unquote(urlparse(source).path), preserving local file forms.
    auto encoded=source.substr(7);
    if(!encoded.starts_with('/')) {
      const auto slash=encoded.find('/');
      encoded=slash==std::string_view::npos?std::string_view{}:encoded.substr(slash);
    }
    encoded=encoded.substr(0,encoded.find_first_of("?#"));
    path.clear();
    const auto hex=[](char c)->int {
      if(c>='0' && c<='9') return c-'0';
      if(c>='a' && c<='f') return c-'a'+10;
      if(c>='A' && c<='F') return c-'A'+10;
      return -1;
    };
    for(std::size_t i=0;i<encoded.size();++i) {
      if(encoded[i]=='%' && i+2<encoded.size() && hex(encoded[i+1])>=0 && hex(encoded[i+2])>=0) {
        path.push_back(static_cast<char>(16*hex(encoded[i+1])+hex(encoded[i+2]))); i+=2;
      } else path.push_back(encoded[i]);
    }
    if(path.find('\0')!=std::string::npos) throw std::invalid_argument("invalid file URL: NUL in path");
  }
  const auto extension=lower(std::filesystem::path(path).extension().string());
  static const std::vector<std::string> extensions{".png",".jpg",".jpeg",".webp",".gif",".mp4",".mkv",".mov",".avi",".webm",".mpeg",".mpg",".m4v",".ts"};
  std::error_code exists_error;
  const bool absolute_file=source.starts_with('/') && std::filesystem::exists(path,exists_error);
  if(absolute_file || source.starts_with("file://") || std::find(extensions.begin(),extensions.end(),extension)!=extensions.end())
    return read_local_media(path,policy,cancelled);
  if(source.starts_with("data:")) {
    auto comma=source.find(',');
    if(comma==std::string_view::npos) throw std::invalid_argument("invalid image data URI");
    source.remove_prefix(comma+1);
  }
  return base64(source);
}

at::Tensor decode_image_rgb(std::string_view bytes) {
  if(bytes.size()>=8 && png_sig_cmp(reinterpret_cast<png_const_bytep>(bytes.data()),0,8)==0) {
    png_structp png=png_create_read_struct(PNG_LIBPNG_VER_STRING,nullptr,nullptr,nullptr);
    if(!png) throw std::runtime_error("cannot allocate PNG decoder");
    png_infop info=png_create_info_struct(png);
    if(!info) {png_destroy_read_struct(&png,nullptr,nullptr);throw std::bad_alloc();}
    // libpng/libjpeg use longjmp. Mutable allocation pointers live on the
    // heap so error cleanup never reads indeterminate automatic variables.
    auto storage=std::make_unique<DecodeStorage>();
    if(setjmp(png_jmpbuf(png))) {
      png_destroy_read_struct(&png,&info,nullptr);
      throw std::invalid_argument("could not decode PNG image");
    }
    PngRead source{bytes}; png_set_read_fn(png,&source,png_read); png_read_info(png,info);
    auto w=png_get_image_width(png,info),h=png_get_image_height(png,info);
    try {check_pixels(w,h);} catch(...) {png_destroy_read_struct(&png,&info,nullptr);throw;}
    int depth=png_get_bit_depth(png,info),color=png_get_color_type(png,info);
    const bool gray16=depth==16 && color==PNG_COLOR_TYPE_GRAY;
    if(color==PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
    if(color==PNG_COLOR_TYPE_GRAY && depth<8) png_set_expand_gray_1_2_4_to_8(png);
    if(depth==16 && !gray16) png_set_strip_16(png);
    if(color==PNG_COLOR_TYPE_GRAY || color==PNG_COLOR_TYPE_GRAY_ALPHA) png_set_gray_to_rgb(png);
    // Palette expansion can introduce tRNS alpha too. PIL.convert("RGB")
    // discards that alpha without compositing.
    png_set_strip_alpha(png);
    png_set_interlace_handling(png); png_read_update_info(png,info);
    auto stride=png_get_rowbytes(png,info);
    storage->raw=static_cast<unsigned char*>(std::malloc(stride*h)); storage->rows=static_cast<png_bytep*>(std::malloc(h*sizeof(png_bytep)));
    if(!storage->raw || !storage->rows) png_error(png,"PNG allocation failed");
    for(png_uint_32 y=0;y<h;++y) storage->rows[y]=storage->raw+y*stride;
    png_read_image(png,storage->rows); png_read_end(png,info); png_destroy_read_struct(&png,&info,nullptr);
    auto* raw=storage->raw;
    if(gray16) for(std::size_t i=0;i<static_cast<std::size_t>(h)*w*3;++i) raw[i]=raw[2*i]?255:raw[2*i+1];
    return chw(raw,h,w);
  }
  if(bytes.size()>=2 && static_cast<unsigned char>(bytes[0])==255 && static_cast<unsigned char>(bytes[1])==216) {
    jpeg_decompress_struct decoder{}; JpegError error{};
    decoder.err=jpeg_std_error(&error.manager); error.manager.error_exit=jpeg_error;
    auto storage=std::make_unique<DecodeStorage>();
    if(setjmp(error.jump)) { jpeg_destroy_decompress(&decoder); throw std::invalid_argument(std::string("could not decode JPEG image: ")+error.message); }
    jpeg_create_decompress(&decoder); jpeg_mem_src(&decoder,reinterpret_cast<const unsigned char*>(bytes.data()),bytes.size());
    jpeg_read_header(&decoder,TRUE);
    try {check_pixels(decoder.image_width,decoder.image_height);} catch(...) {jpeg_destroy_decompress(&decoder);throw;}
    bool cmyk=decoder.jpeg_color_space==JCS_CMYK || decoder.jpeg_color_space==JCS_YCCK;
    decoder.out_color_space=cmyk?JCS_CMYK:JCS_RGB;
    jpeg_start_decompress(&decoder);
    auto w=decoder.output_width,h=decoder.output_height; auto channels=decoder.output_components;
    storage->raw=static_cast<unsigned char*>(std::malloc(static_cast<std::size_t>(h)*w*channels));
    auto* raw=storage->raw;
    if(!raw) { jpeg_destroy_decompress(&decoder); throw std::bad_alloc(); }
    while(decoder.output_scanline<h) { JSAMPROW row=raw+static_cast<std::size_t>(decoder.output_scanline)*w*channels; jpeg_read_scanlines(&decoder,&row,1); }
    jpeg_finish_decompress(&decoder); bool warnings=error.manager.num_warnings!=0; jpeg_destroy_decompress(&decoder);
    if(warnings) throw std::invalid_argument("could not decode truncated JPEG image");
    if(cmyk) for(std::size_t i=0;i<static_cast<std::size_t>(w)*h;++i) {
      auto k=raw[4*i+3]; for(int c=0;c<3;++c) raw[3*i+c]=(raw[4*i+c]*k+127)/255;
    }
    return chw(raw,h,w);
  }
  throw std::invalid_argument("unsupported image codec: native processor requires PNG or JPEG");
}
} // namespace qvac_grid
