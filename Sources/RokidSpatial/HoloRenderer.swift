// Draws the Revit model as a hologram hanging in the room, turned and
// sliced by hand gestures, with the element under the line of sight lit up.
//
// All geometry goes in one vertex buffer and one draw (two, if anything is
// see-through), rebuilt off the render thread when the model changes.
// Normals are never sent: faces shade from screen-space derivatives of their
// own position, which gives crisp flat shading for architecture.

import Foundation
import Metal
import MetalKit
import simd
import RokidKit

private let holoShaderSource = """
#include <metal_stdlib>
using namespace metal;

struct HoloVertex {
    packed_float3 position;   // Revit axes, metres from origin
    uchar4 colour;
    uint idLo;
    uint idHi;
};

struct HoloUniforms {
    float4x4 mvp;
    float4x4 model;
    float4 params;   // x section z, y style (0 material, 1 hologram), z time, w dim
    uint4 hover;     // lo, hi, valid, selected count
    uint4 selected[16];  // pairs: (lo, hi, lo, hi)
};

struct HoloOut {
    float4 position [[position]];
    float3 world;
    float modelZ;
    float4 colour;
    float highlight;   // 1 hovered, 2 selected, 3 both
};

vertex HoloOut holoVertex(uint vid [[vertex_id]],
                          const device HoloVertex *vertices [[buffer(0)]],
                          constant HoloUniforms &u [[buffer(1)]])
{
    HoloVertex v = vertices[vid];
    float4 p = float4(float3(v.position), 1.0);
    HoloOut out;
    out.position = u.mvp * p;
    out.world = (u.model * p).xyz;
    out.modelZ = v.position[2];
    out.colour = float4(v.colour) / 255.0;
    float h = 0;
    if (u.hover.z != 0 && v.idLo == u.hover.x && v.idHi == u.hover.y) h += 1;
    for (uint k = 0; k < u.hover.w && k < 32; k++) {
        uint4 pair = u.selected[k / 2];
        uint lo = (k % 2 == 0) ? pair.x : pair.z;
        uint hi = (k % 2 == 0) ? pair.y : pair.w;
        if (v.idLo == lo && v.idHi == hi) { h += 2; break; }
    }
    out.highlight = h;
    return out;
}

fragment float4 holoFragment(HoloOut in [[stage_in]],
                             constant HoloUniforms &u [[buffer(1)]])
{
    if (in.modelZ > u.params.x) discard_fragment();
    float3 n = normalize(cross(dfdx(in.world), dfdy(in.world)));
    float3 view = normalize(-in.world);
    float diffuse = 0.32 + 0.68 * abs(dot(n, normalize(float3(0.35, 0.85, 0.4))));
    float rim = pow(1.0 - abs(dot(n, view)), 2.5);
    float3 cyan = float3(0.3, 0.85, 1.0);
    float3 c;
    if (u.params.y > 0.5) {
        // Hologram: one hue, light from the faces' turn, a faint scan.
        float scan = 0.94 + 0.06 * sin(in.world.y * 600.0 + u.params.z * 3.0);
        c = cyan * (0.22 + 0.55 * diffuse) * scan + rim * float3(0.6, 0.95, 1.0) * 0.8;
    } else {
        c = in.colour.rgb * diffuse + rim * cyan * 0.45;
    }
    // The cut glows where it slices through.
    if (u.params.x < 1e20) {
        float near = 1.0 - saturate((u.params.x - in.modelZ) / 0.25);
        c += cyan * near * near * 0.7;
    }
    if (in.highlight >= 2) c = mix(c, float3(1.0, 0.62, 0.15), 0.6);
    if (fmod(in.highlight, 2.0) >= 1) c += float3(0.25, 0.3, 0.35);
    float alpha = u.params.y > 0.5 ? min(in.colour.a, 0.85) : in.colour.a;
    return float4(c * u.params.w, alpha);
}
"""

final class HoloRenderer: @unchecked Sendable {
    let model = HoloModel()
    /// 0 material colours, 1 one-hue hologram.
    var style: Int = 0
    /// Called (on the render thread) when a tap picks an element, or nil to clear.
    var onPick: ((Int64?) -> Void)?

    private let device: MTLDevice
    private let pipelines: [MTLRenderPipelineState]       // opaque, per framebuffer format
    private let blendedPipelines: [MTLRenderPipelineState]
    private let depthOn: MTLDepthStencilState
    private let depthReadOnly: MTLDepthStencilState
    private var depthTexture: MTLTexture?

    private struct Built {
        let generation: Int
        let vertices: MTLBuffer
        let indices: MTLBuffer
        let opaqueCount: Int
        let blendedCount: Int
    }
    private let buildLock = NSLock()
    private var built: Built?
    private var building = false
    private let buildQueue = DispatchQueue(label: "holo-build", qos: .userInitiated)

    // Render-thread state.
    private var pose = HoloPose()
    private var placedGeneration = -1
    private var needsPlacement = true
    private let gestureLock = NSLock()
    private var pendingGestures: [(String, Float, Float)] = []
    private var hovered: Int64?
    private var pickInFlight = false
    private let pickLock = NSLock()
    private let start = CFAbsoluteTimeGetCurrent()

    private static let diagonalFOV: Float = 50 * .pi / 180

    init?(device: MTLDevice) {
        self.device = device
        do {
            let library = try device.makeLibrary(source: holoShaderSource, options: nil)
            func make(_ format: MTLPixelFormat, blended: Bool) throws -> MTLRenderPipelineState {
                let d = MTLRenderPipelineDescriptor()
                d.vertexFunction = library.makeFunction(name: "holoVertex")
                d.fragmentFunction = library.makeFunction(name: "holoFragment")
                d.colorAttachments[0].pixelFormat = format
                d.depthAttachmentPixelFormat = .depth32Float
                if blended {
                    let b = d.colorAttachments[0]!
                    b.isBlendingEnabled = true
                    b.rgbBlendOperation = .add
                    b.sourceRGBBlendFactor = .sourceAlpha
                    b.destinationRGBBlendFactor = .oneMinusSourceAlpha
                    b.sourceAlphaBlendFactor = .one
                    b.destinationAlphaBlendFactor = .oneMinusSourceAlpha
                }
                return try device.makeRenderPipelineState(descriptor: d)
            }
            pipelines = try [make(.bgra8Unorm, blended: false), make(.bgra8Unorm_srgb, blended: false)]
            blendedPipelines = try [make(.bgra8Unorm, blended: true), make(.bgra8Unorm_srgb, blended: true)]
        } catch {
            AppLog.append("holo: shaders failed: \(error)")
            return nil
        }
        let on = MTLDepthStencilDescriptor()
        on.depthCompareFunction = .less
        on.isDepthWriteEnabled = true
        let read = MTLDepthStencilDescriptor()
        read.depthCompareFunction = .less
        read.isDepthWriteEnabled = false
        guard let a = device.makeDepthStencilState(descriptor: on),
              let b = device.makeDepthStencilState(descriptor: read) else { return nil }
        depthOn = a
        depthReadOnly = b
    }

    /// Hand gestures from Skydive (any thread).
    func enqueue(_ gestures: [(String, Float, Float)]) {
        gestureLock.lock(); pendingGestures.append(contentsOf: gestures); gestureLock.unlock()
    }

    /// Put the model straight ahead again at its starting size.
    func replace() { gestureLock.lock(); needsPlacement = true; gestureLock.unlock() }

    var hasSomethingToShow: Bool { model.hasGeometry }

    /// Draw the hologram into `target` (the drawable's texture). Returns false if there is nothing to draw yet.
    func draw(commandBuffer: MTLCommandBuffer, target: MTLTexture, head: simd_quatf, dim: Float) -> Bool {
        rebuildIfNeeded()
        buildLock.lock(); let built = self.built; buildLock.unlock()
        guard let built else { return false }

        // Gestures and placement, on this thread only.
        gestureLock.lock()
        let gestures = pendingGestures
        pendingGestures.removeAll()
        let place = needsPlacement || placedGeneration < 0
        needsPlacement = false
        gestureLock.unlock()
        if place {
            pose.place(head: head, lo: model.lo, hi: model.hi)
            placedGeneration = built.generation
        }
        var tapped = false
        for (kind, a, b) in gestures {
            if kind == "tap" { tapped = true } else { pose.applyGesture(kind, a, b) }
        }

        let width = target.width, height = target.height
        if depthTexture?.width != width || depthTexture?.height != height {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .depth32Float, width: width, height: height, mipmapped: false)
            d.usage = .renderTarget
            d.storageMode = .private
            depthTexture = device.makeTexture(descriptor: d)
        }
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = target
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        pass.colorAttachments[0].storeAction = .store
        pass.depthAttachment.texture = depthTexture
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.clearDepth = 1
        pass.depthAttachment.storeAction = .dontCare
        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: pass) else { return false }

        let aspect = Float(width) / Float(max(height, 1))
        let diagonalTangent = tan(Self.diagonalFOV / 2)
        let verticalTangent = diagonalTangent / (1 + aspect * aspect).squareRoot()
        let projection = simd_float4x4.perspective(fovYRadians: 2 * atan(verticalTangent), aspect: aspect, near: 0.02, far: 100)
        let centre = (model.lo + model.hi) / 2
        let modelMatrix = pose.modelMatrix(centre: centre)
        let view = simd_float4x4(head.inverse.normalized)
        let sectionZ = pose.sectionZ(lo: model.lo, hi: model.hi)

        // What the line of sight touches: picked off this thread, a frame or two behind.
        let inverse = modelMatrix.inverse
        let eye = inverse * SIMD4<Float>(0, 0, 0, 1)
        let dirWorld = head.act(SIMD3<Float>(0, 0, -1))
        let dir = simd_normalize((inverse * SIMD4(dirWorld, 0)).xyz)
        requestPick(origin: SIMD3(eye.x, eye.y, eye.z) / eye.w, direction: dir, sectionZ: sectionZ)
        pickLock.lock(); let hover = hovered; pickLock.unlock()
        if tapped {
            onPick?(hover)
            model.setSelected(hover.map { [$0] } ?? [])
        }

        var uniforms = HoloUniformsCPU()
        uniforms.mvp = projection * view * modelMatrix
        uniforms.model = view * modelMatrix
        uniforms.params = SIMD4(sectionZ.isFinite ? sectionZ : 1e30, Float(style), Float(CFAbsoluteTimeGetCurrent() - start), dim)
        if let hover {
            uniforms.hover = SIMD4(UInt32(truncatingIfNeeded: hover), UInt32(truncatingIfNeeded: hover >> 32), 1, 0)
        }
        let selected = Array(model.selected.prefix(32))
        uniforms.hover.w = UInt32(selected.count)
        withUnsafeMutableBytes(of: &uniforms.selected) { raw in
            let words = raw.bindMemory(to: UInt32.self)
            for (k, id) in selected.enumerated() {
                words[k * 2] = UInt32(truncatingIfNeeded: id)
                words[k * 2 + 1] = UInt32(truncatingIfNeeded: id >> 32)
            }
        }

        let fb = target.pixelFormat == .bgra8Unorm_srgb ? 1 : 0
        encoder.setVertexBuffer(built.vertices, offset: 0, index: 0)
        encoder.setVertexBytes(&uniforms, length: MemoryLayout<HoloUniformsCPU>.stride, index: 1)
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<HoloUniformsCPU>.stride, index: 1)
        encoder.setCullMode(.none)
        if built.opaqueCount > 0 {
            encoder.setRenderPipelineState(pipelines[fb])
            encoder.setDepthStencilState(depthOn)
            encoder.drawIndexedPrimitives(type: .triangle, indexCount: built.opaqueCount, indexType: .uint32,
                                          indexBuffer: built.indices, indexBufferOffset: 0)
        }
        if built.blendedCount > 0 {
            encoder.setRenderPipelineState(blendedPipelines[fb])
            encoder.setDepthStencilState(depthReadOnly)
            encoder.drawIndexedPrimitives(type: .triangle, indexCount: built.blendedCount, indexType: .uint32,
                                          indexBuffer: built.indices, indexBufferOffset: built.opaqueCount * 4)
        }
        encoder.endEncoding()
        return true
    }

    private func requestPick(origin: SIMD3<Float>, direction: SIMD3<Float>, sectionZ: Float) {
        pickLock.lock()
        guard !pickInFlight else { pickLock.unlock(); return }
        pickInFlight = true
        pickLock.unlock()
        buildQueue.async { [weak self] in
            guard let self else { return }
            let hit = self.model.pick(origin: origin, direction: direction, sectionZ: sectionZ)
            self.pickLock.lock()
            self.hovered = hit
            self.pickInFlight = false
            self.pickLock.unlock()
        }
    }

    /// Rebuild the GPU buffers when the model changed, at most a few times a second while it streams in.
    private var lastBuild: CFAbsoluteTime = 0
    /// Wait for any rebuild in flight (tests and tools only).
    func waitForBuild() { buildQueue.sync {} }

    private func rebuildIfNeeded() {
        buildLock.lock()
        let current = built?.generation ?? -1
        let now = CFAbsoluteTimeGetCurrent()
        guard model.generation != current, !building, now - lastBuild > 0.25 else { buildLock.unlock(); return }
        building = true
        lastBuild = now
        buildLock.unlock()
        buildQueue.async { [weak self] in
            guard let self else { return }
            let result = self.build()
            self.buildLock.lock()
            if let result { self.built = result } else if !self.model.hasGeometry { self.built = nil }
            self.building = false
            self.buildLock.unlock()
        }
    }

    private func build() -> Built? {
        let (generation, pieces) = model.snapshot()
        let vertexCount = pieces.reduce(0) { $0 + $1.positions.count }
        guard vertexCount > 0 else { return nil }
        let stride = 24
        guard let vertices = device.makeBuffer(length: vertexCount * stride, options: .storageModeShared) else { return nil }
        var opaque: [UInt32] = [], blended: [UInt32] = []
        opaque.reserveCapacity(pieces.reduce(0) { $0 + $1.indices.count })
        let raw = vertices.contents()
        var base = 0
        for piece in pieces {
            let colour = SIMD4<UInt8>(UInt8(piece.rgba.x * 255), UInt8(piece.rgba.y * 255), UInt8(piece.rgba.z * 255), UInt8(piece.rgba.w * 255))
            let lo = UInt32(truncatingIfNeeded: piece.id), hi = UInt32(truncatingIfNeeded: piece.id >> 32)
            for (k, p) in piece.positions.enumerated() {
                let at = raw + (base + k) * stride
                at.storeBytes(of: p.x, toByteOffset: 0, as: Float.self)
                at.storeBytes(of: p.y, toByteOffset: 4, as: Float.self)
                at.storeBytes(of: p.z, toByteOffset: 8, as: Float.self)
                at.storeBytes(of: colour, toByteOffset: 12, as: SIMD4<UInt8>.self)
                at.storeBytes(of: lo, toByteOffset: 16, as: UInt32.self)
                at.storeBytes(of: hi, toByteOffset: 20, as: UInt32.self)
            }
            let see = piece.rgba.w < 0.99
            for i in piece.indices {
                if see { blended.append(UInt32(base) + UInt32(i)) } else { opaque.append(UInt32(base) + UInt32(i)) }
            }
            base += piece.positions.count
        }
        let all = opaque + blended
        guard let indices = device.makeBuffer(bytes: all, length: max(all.count, 1) * 4, options: .storageModeShared) else { return nil }
        return Built(generation: generation, vertices: vertices, indices: indices,
                     opaqueCount: opaque.count, blendedCount: blended.count)
    }
}

/// CPU mirror of the shader's HoloUniforms.
private struct HoloUniformsCPU {
    var mvp = matrix_identity_float4x4
    var model = matrix_identity_float4x4
    var params = SIMD4<Float>(1e30, 0, 0, 1)
    var hover = SIMD4<UInt32>(0, 0, 0, 0)
    var selected: (SIMD4<UInt32>, SIMD4<UInt32>, SIMD4<UInt32>, SIMD4<UInt32>,
                   SIMD4<UInt32>, SIMD4<UInt32>, SIMD4<UInt32>, SIMD4<UInt32>,
                   SIMD4<UInt32>, SIMD4<UInt32>, SIMD4<UInt32>, SIMD4<UInt32>,
                   SIMD4<UInt32>, SIMD4<UInt32>, SIMD4<UInt32>, SIMD4<UInt32>) =
        (.zero, .zero, .zero, .zero, .zero, .zero, .zero, .zero,
         .zero, .zero, .zero, .zero, .zero, .zero, .zero, .zero)
}

private extension SIMD4 where Scalar == Float {
    var xyz: SIMD3<Float> { SIMD3(x, y, z) }
}
