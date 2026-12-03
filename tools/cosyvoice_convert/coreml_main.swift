import CoreML
import Foundation

private struct Tensor: Codable {
    let shape: [Int]
    let integer: Bool
    let bytes: Data

    func input() throws -> MLFeatureValue {
        let array = try MLMultiArray(shape: shape.map { NSNumber(value: $0) },
                                     dataType: integer ? .int32 : .float32)
        guard bytes.count == array.count * MemoryLayout<Float>.size else { throw Problem.invalidTensor }
        let buffer = UnsafeMutableRawBufferPointer(start: array.dataPointer, count: bytes.count)
        bytes.copyBytes(to: buffer)
        return MLFeatureValue(multiArray: array)
    }

    static func output(_ array: MLMultiArray) -> Tensor {
        let shape = array.shape.map(\.intValue)
        let integer = array.dataType == .int32
        let bytes: Data
        if integer {
            let values = (0..<array.count).map { array[$0].int32Value }
            bytes = values.withUnsafeBufferPointer { Data(buffer: $0) }
        } else {
            let values = (0..<array.count).map { array[$0].floatValue }
            bytes = values.withUnsafeBufferPointer { Data(buffer: $0) }
        }
        return Tensor(shape: shape, integer: integer, bytes: bytes)
    }
}

private enum Problem: Error { case invalidTensor }

private struct Request: Decodable {
    let graph: String
    let path: URL
    let inputs: [String: Tensor]
}

private struct Response: Encodable {
    var outputs: [String: Tensor]?
    var failure: String?
}

@main
struct StudioVoiceCoreMLProbe {
    static func main() throws {
        let decoder = JSONDecoder()
        let encoder = JSONEncoder()
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuOnly
        var loaded: [String: (URL, MLModel)] = [:]
        while let line = readLine() {
            let response = autoreleasepool {
                do {
                    let request = try decoder.decode(Request.self, from: Data(line.utf8))
                    let model: MLModel
                    if let current = loaded[request.graph], current.0 == request.path {
                        model = current.1
                    } else {
                        loaded[request.graph] = nil
                        model = try MLModel(contentsOf: request.path, configuration: configuration)
                        loaded[request.graph] = (request.path, model)
                    }
                    let features = try MLDictionaryFeatureProvider(dictionary: request.inputs.mapValues { try $0.input() })
                    let result = try model.prediction(from: features)
                    var outputs: [String: Tensor] = [:]
                    for name in result.featureNames {
                        guard let array = result.featureValue(for: name)?.multiArrayValue else { throw Problem.invalidTensor }
                        outputs[name] = Tensor.output(array)
                    }
                    return Response(outputs: outputs)
                } catch {
                    return Response(failure: String(describing: error))
                }
            }
            FileHandle.standardOutput.write(try encoder.encode(response))
            FileHandle.standardOutput.write(Data([10]))
        }
    }
}
